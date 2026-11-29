//! MJCF (MuJoCo XML) loading. The robot becomes a [`RobotDescription`]; static geometry becomes
//! scene shapes. Covers what kinematics and collision need: `<include>`, `<default>` classes and
//! `childclass`, the compiler's angle units, mesh directory and Euler sequence, every orientation
//! form, bodies with several joints, free (`freejoint` or `type="free"`) and ball joints,
//! `fromto`, `<equality><joint>` as mimic joints, named `<site>`s as frames a hand's frame may be
//! named by, and `<contact><exclude>` as pairs of links that never collide. For torque limits: each
//! body's `<inertial>` (or, as MuJoCo's `inertiafromgeom` says, the mass of its geoms), joint
//! `armature` and `actuatorfrcrange`, and each joint actuator's `gear` times its `forcerange` (a
//! motor's `ctrlrange` where it has none).
//!
//! Body subtrees that contain a joint are the robot; bodies with no joint anywhere below them, and
//! geoms placed directly in the world body, are the scene. Named top-level bodies that move as one
//! piece are the scene's bodies, each with its shapes in its own frame, and not its fixed shapes:
//! a subtree with no joint but a free one of the body's own, or a jointless mocap body. `connect`
//! equalities close kinematic loops, which `loops.rs` solves; joints that actuators drive (directly
//! or through a fixed tendon) drive them. `weld` equalities are ignored.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use glam::{Mat3, Quat, Vec3};
use roxmltree::{Document, Node};

use crate::description::{
    BodyDesc, Curve, FrameDesc, Geometry, JointDesc, JointType, LinkDesc, LinkMass, LoopClosure,
    Mimic, Model, RobotDescription, Shape, Solid, UNLIMITED,
};
use crate::dynamics::Inertial;
use crate::robot::Transform;

/// The world body's link name.
pub(crate) const WORLD: &str = "world";

/// An XML element with `<include>`s spliced in.
struct Element {
    tag: String,
    attrs: Vec<(String, String)>,
    children: Vec<Element>,
}

impl Element {
    fn attr(&self, name: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn children<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a Element> + 'a {
        self.children.iter().filter(move |c| c.tag == tag)
    }
}

/// Reads `path`, splicing the children of every `<include file>` (relative to `root_dir`, the
/// main model's directory) in its place.
fn read(path: &Path, root_dir: &Path, depth: usize) -> Result<Element> {
    ensure!(depth < 16, "includes nest too deeply at {}", path.display());
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let doc = Document::parse(&text).with_context(|| format!("parsing {}", path.display()))?;
    convert(doc.root_element(), root_dir, depth)
}

fn convert(node: Node, root_dir: &Path, depth: usize) -> Result<Element> {
    let mut children = vec![];
    let elements = node.children().filter(|c| c.is_element());
    for c in elements {
        if c.has_tag_name("include") {
            let file = c.attribute("file").context("<include> without file")?;
            children.extend(read(&root_dir.join(file), root_dir, depth + 1)?.children);
        } else {
            children.push(convert(c, root_dir, depth)?);
        }
    }
    Ok(Element {
        tag: node.tag_name().name().to_string(),
        attrs: node
            .attributes()
            .map(|a| (a.name().to_string(), a.value().to_string()))
            .collect(),
        children,
    })
}

/// `<compiler>` settings that change how numbers are read.
struct Compiler {
    degrees: bool,
    eulerseq: Vec<char>,
    meshdir: PathBuf,
    /// Whether free bodies without children have their frames moved to their inertial frames.
    alignfree: bool,
    /// When a body's mass comes from its geoms (`inertiafromgeom`): `None` for "auto", where it
    /// has no `<inertial>`.
    inertia_from_geoms: Option<bool>,
    /// Least mass of every body (`boundmass`).
    bound_mass: f32,
    /// A compiler setting that changes every body's mass in a way not translated here, by name.
    rescaled: Option<&'static str>,
    /// The geom groups whose geoms weigh (`inertiagrouprange`).
    weighed: [i64; 2],
}

/// Attribute defaults per class and element tag; "main" is the root class.
struct Defaults {
    parent: HashMap<String, String>,
    attrs: HashMap<(String, String), Vec<(String, String)>>,
}

impl Defaults {
    fn collect(model: &Element) -> Result<Self> {
        let mut d = Defaults {
            parent: HashMap::new(),
            attrs: HashMap::new(),
        };
        for top in model.children("default") {
            d.add(top, "main", None)?;
        }
        Ok(d)
    }

    fn add(&mut self, el: &Element, class: &str, parent: Option<&str>) -> Result<()> {
        if let Some(p) = parent {
            self.parent.insert(class.to_string(), p.to_string());
        }
        for c in &el.children {
            if c.tag == "default" {
                let name = c.attr("class").context("nested <default> without class")?;
                self.add(c, name, Some(class))?;
            } else {
                self.attrs
                    .entry((class.to_string(), c.tag.clone()))
                    .or_default()
                    .extend(c.attrs.iter().cloned());
            }
        }
        Ok(())
    }

    /// The element's attributes over its class's defaults (and the class's ancestors').
    fn resolve(&self, el: &Element, inherited: &str) -> Result<Vec<(String, String)>> {
        let class = el.attr("class").unwrap_or(inherited);
        let mut chain = vec![class.to_string()];
        while let Some(p) = self.parent.get(chain.last().expect("starts with a class")) {
            chain.push(p.clone());
        }
        ensure!(
            class == "main" || self.parent.contains_key(class),
            "unknown default class '{class}'"
        );
        let mut out: Vec<(String, String)> = vec![];
        for c in chain.iter().rev() {
            for (k, v) in self
                .attrs
                .get(&(c.clone(), el.tag.clone()))
                .into_iter()
                .flatten()
            {
                set(&mut out, k, v);
            }
        }
        for (k, v) in &el.attrs {
            set(&mut out, k, v);
        }
        Ok(out)
    }
}

fn set(attrs: &mut Vec<(String, String)>, k: &str, v: &str) {
    match attrs.iter_mut().find(|(key, _)| key == k) {
        Some(entry) => entry.1 = v.to_string(),
        None => attrs.push((k.to_string(), v.to_string())),
    }
}

/// Resolved attributes of one element.
struct Attrs(Vec<(String, String)>);

impl Attrs {
    fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn floats(&self, name: &str) -> Result<Option<Vec<f32>>> {
        self.get(name)
            .map(|v| {
                v.split_whitespace()
                    .map(|x| {
                        x.parse::<f32>()
                            .with_context(|| format!("'{name}' is not a list of numbers: {v}"))
                    })
                    .collect()
            })
            .transpose()
    }

    fn vec3(&self, name: &str) -> Result<Option<Vec3>> {
        match self.floats(name)? {
            Some(v) if v.len() == 3 => Ok(Some(Vec3::new(v[0], v[1], v[2]))),
            Some(v) => bail!("'{name}' needs 3 numbers, got {}", v.len()),
            None => Ok(None),
        }
    }
}

impl Compiler {
    fn angle(&self, v: f32) -> f32 {
        if self.degrees { v.to_radians() } else { v }
    }

    /// The frame an element's `pos` and orientation attributes describe.
    fn frame(&self, a: &Attrs) -> Result<Transform> {
        let trans = a.vec3("pos")?.unwrap_or(Vec3::ZERO);
        Ok(Transform {
            rot: Mat3::from_quat(self.orientation(a)?),
            trans,
        })
    }

    fn orientation(&self, a: &Attrs) -> Result<Quat> {
        if let Some(q) = a.floats("quat")? {
            ensure!(q.len() == 4, "quat needs 4 numbers");
            return Ok(Quat::from_xyzw(q[1], q[2], q[3], q[0]).normalize());
        }
        if let Some(v) = a.floats("axisangle")? {
            ensure!(v.len() == 4, "axisangle needs 4 numbers");
            return Ok(Quat::from_axis_angle(
                Vec3::new(v[0], v[1], v[2]).normalize(),
                self.angle(v[3]),
            ));
        }
        if let Some(v) = a.floats("euler")? {
            ensure!(v.len() == 3, "euler needs 3 numbers");
            let mut q = Quat::IDENTITY;
            for (&axis, &angle) in self.eulerseq.iter().zip(&v) {
                let r = match axis.to_ascii_lowercase() {
                    'x' => Quat::from_rotation_x(self.angle(angle)),
                    'y' => Quat::from_rotation_y(self.angle(angle)),
                    'z' => Quat::from_rotation_z(self.angle(angle)),
                    other => bail!("eulerseq has invalid axis '{other}'"),
                };
                // Lowercase axes rotate with the frame (intrinsic), uppercase ones stay fixed.
                q = if axis.is_ascii_lowercase() {
                    q * r
                } else {
                    r * q
                };
            }
            return Ok(q);
        }
        if let Some(v) = a.floats("xyaxes")? {
            ensure!(v.len() == 6, "xyaxes needs 6 numbers");
            let x = Vec3::new(v[0], v[1], v[2]).normalize();
            let y =
                (Vec3::new(v[3], v[4], v[5]) - x * x.dot(Vec3::new(v[3], v[4], v[5]))).normalize();
            return Ok(Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y))));
        }
        if let Some(z) = a.vec3("zaxis")? {
            return Ok(Quat::from_rotation_arc(Vec3::Z, z.normalize()));
        }
        Ok(Quat::IDENTITY)
    }
}

pub(crate) fn load(path: &Path) -> Result<Model> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let model = read(path, dir, 0)?;
    ensure!(
        model.tag == "mujoco",
        "{}: the root element must be <mujoco>",
        path.display()
    );
    let mut compiler = Compiler {
        degrees: true,
        eulerseq: "xyz".chars().collect(),
        meshdir: dir.to_path_buf(),
        alignfree: false,
        inertia_from_geoms: None,
        bound_mass: 0.0,
        rescaled: None,
        weighed: [0, 5],
    };
    for c in model.children("compiler") {
        if let Some(angle) = c.attr("angle") {
            compiler.degrees = match angle {
                "degree" => true,
                "radian" => false,
                other => bail!("unknown compiler angle '{other}'"),
            };
        }
        if let Some(seq) = c.attr("eulerseq") {
            compiler.eulerseq = seq.chars().collect();
            ensure!(compiler.eulerseq.len() == 3, "eulerseq needs 3 axes");
        }
        if let Some(d) = c.attr("meshdir").or_else(|| c.attr("assetdir")) {
            compiler.meshdir = dir.join(d);
        }
        if let Some(align) = c.attr("alignfree") {
            compiler.alignfree = boolean("alignfree", align)?;
        }
        let a = Attrs(c.attrs.clone());
        compiler.inertia_from_geoms = match a.get("inertiafromgeom") {
            None | Some("auto") => compiler.inertia_from_geoms,
            Some(v) => Some(boolean("inertiafromgeom", v)?),
        };
        let scalar = |name: &str| -> Result<Option<f32>> {
            Ok(a.floats(name)?.and_then(|v| v.first().copied()))
        };
        compiler.bound_mass = scalar("boundmass")?.unwrap_or(compiler.bound_mass);
        if let Some(range) = a.floats("inertiagrouprange")? {
            ensure!(range.len() == 2, "inertiagrouprange needs 2 numbers");
            compiler.weighed = [range[0] as i64, range[1] as i64];
        }
        if scalar("boundinertia")?.is_some_and(|m| m > 0.0) {
            compiler.rescaled = Some("boundinertia");
        }
        if scalar("settotalmass")?.is_some_and(|m| m > 0.0) {
            compiler.rescaled = Some("settotalmass");
        }
        if a.get("balanceinertia") == Some("true") {
            compiler.rescaled = Some("balanceinertia");
        }
    }
    let defaults = Defaults::collect(&model)?;
    let mut meshes = HashMap::new();
    // Meshes whose mass MuJoCo takes otherwise than from their convex hull, and how.
    let mut solids: HashMap<String, String> = HashMap::new();
    for asset in model.children("asset") {
        for m in asset.children("mesh") {
            let a = Attrs(defaults.resolve(m, "main")?);
            let file = a
                .get("file")
                .context("only meshes from files are supported")?;
            let name = a.get("name").map(str::to_string).unwrap_or_else(|| {
                Path::new(file)
                    .file_stem()
                    .map_or_else(|| file.to_string(), |s| s.to_string_lossy().into_owned())
            });
            let scale = a.vec3("scale")?.unwrap_or(Vec3::ONE);
            if let Some(mode) = a.get("inertia") {
                solids.insert(name.clone(), mode.to_string());
            }
            meshes.insert(name, (compiler.meshdir.join(file), scale));
        }
    }
    let mut out = Builder {
        compiler: &compiler,
        defaults: &defaults,
        meshes: &meshes,
        solids: &solids,
        links: vec![LinkDesc {
            name: WORLD.into(),
            ..Default::default()
        }],
        joints: vec![],
        scene: vec![],
        bodies: vec![],
        frames: vec![],
    };
    for world in model.children("worldbody") {
        for g in world.children("geom") {
            if let Some((true, shape)) = out.geom(g, "main")? {
                let attrs = Attrs(g.attrs.clone());
                let name = attrs.get("name").unwrap_or_default().to_string();
                out.scene.push((name, shape));
            }
        }
        for body in world.children("body") {
            let moving = out.moving_body(body)?;
            if has_joint(body) {
                out.body(body, WORLD, Transform::IDENTITY, "main")?;
            } else if moving.is_none() {
                out.static_body(body, Transform::IDENTITY, "main")?;
            }
            out.bodies.extend(moving);
        }
    }
    let mut loops = vec![];
    for eq in model.children("equality") {
        for j in eq.children("joint") {
            out.mimic(j)?;
        }
        for (k, c) in eq.children("connect").enumerate() {
            let a = Attrs(c.attrs.clone());
            let (Some(body1), Some(body2)) = (a.get("body1"), a.get("body2")) else {
                bail!("connect equalities between sites are not supported; name body1 and body2");
            };
            let anchor = a
                .vec3("anchor")?
                .context("connect equality without an anchor")?;
            let name = a
                .get("name")
                .map_or_else(|| format!("connect {k} ({body1}, {body2})"), str::to_string);
            loops.push(LoopClosure {
                name,
                links: [body1.to_string(), body2.to_string()],
                anchors: (anchor, None),
            });
        }
    }
    // Joints that actuators drive, directly or through a fixed tendon. A model without actuators
    // drives every joint.
    let mut tendons: HashMap<&str, Vec<&str>> = HashMap::new();
    for t in model.children("tendon") {
        for fixed in t.children("fixed") {
            let joints = fixed
                .children("joint")
                .filter_map(|j| j.attr("joint"))
                .collect();
            tendons.insert(fixed.attr("name").unwrap_or_default(), joints);
        }
    }
    let mut driven: Vec<&str> = vec![];
    let mut any_actuator = false;
    for actuators in model.children("actuator") {
        for act in &actuators.children {
            any_actuator = true;
            driven.extend(act.attr("joint"));
            driven.extend(
                act.attr("tendon")
                    .and_then(|t| tendons.get(t))
                    .into_iter()
                    .flatten(),
            );
        }
    }
    for j in &mut out.joints {
        j.actuated = !any_actuator || driven.contains(&j.name.as_str());
    }
    // What the actuators on each joint give together, where every one of them is limited:
    // `gear` times its force range, or a motor's control range, which its force follows.
    let mut forces: HashMap<String, [f32; 2]> = HashMap::new();
    for actuators in model.children("actuator") {
        for act in &actuators.children {
            let Some(joint) = act.attr("joint") else {
                continue;
            };
            let a = Attrs(defaults.resolve_actuator(act)?);
            let gear = a
                .floats("gear")?
                .and_then(|g| g.first().copied())
                .unwrap_or(1.0);
            let range = |name: &str, limited: &str| -> Result<Option<[f32; 2]>> {
                let range = a.floats(name)?;
                let on = match a.get(limited).unwrap_or("auto") {
                    "auto" => range.is_some(),
                    v => boolean(limited, v)?,
                };
                Ok(range
                    .filter(|r| on && r.len() == 2 && r[0] <= r[1])
                    .map(|r| [r[0], r[1]]))
            };
            let force = match range("forcerange", "forcelimited")? {
                Some(r) => Some(r),
                None if act.tag == "motor" => range("ctrlrange", "ctrllimited")?,
                None => None,
            };
            let geared = force.map_or(UNLIMITED, |[lo, hi]| {
                let (a, b) = (gear * lo, gear * hi);
                [a.min(b), a.max(b)]
            });
            let total = forces.entry(joint.to_string()).or_insert([0.0, 0.0]);
            *total = [total[0] + geared[0], total[1] + geared[1]];
        }
    }
    for j in &mut out.joints {
        if let Some(&[lo, hi]) = forces.get(&j.name) {
            j.torque = [j.torque[0].max(lo), j.torque[1].min(hi)];
        }
    }
    // Pairs of bodies MuJoCo excludes from contact.
    let mut ignore = vec![];
    for contact in model.children("contact") {
        for exclude in contact.children("exclude") {
            let (Some(a), Some(b)) = (exclude.attr("body1"), exclude.attr("body2")) else {
                bail!("contact exclude without body1 and body2");
            };
            ignore.push([a.to_string(), b.to_string()]);
        }
    }
    let name = model.attr("model").unwrap_or("mjcf").to_string();
    let robot = RobotDescription {
        name,
        links: out.links,
        joints: out.joints,
        loops,
        frames: out.frames,
        ignore,
    };
    Ok(Model {
        robot,
        scene: out.scene,
        bodies: out.bodies,
    })
}

fn has_joint(body: &Element) -> bool {
    body.children
        .iter()
        .any(|c| matches!(c.tag.as_str(), "joint" | "freejoint"))
        || body.children("body").any(has_joint)
}

struct Builder<'model> {
    compiler: &'model Compiler,
    defaults: &'model Defaults,
    meshes: &'model HashMap<String, (PathBuf, Vec3)>,
    /// Meshes whose mass MuJoCo takes otherwise than from their convex hull, and how.
    solids: &'model HashMap<String, String>,
    links: Vec<LinkDesc>,
    joints: Vec<JointDesc>,
    scene: Vec<(String, Shape)>,
    bodies: Vec<BodyDesc>,
    frames: Vec<FrameDesc>,
}

impl Builder<'_> {
    /// Adds `body` below link `parent`, `offset` being the parent body's frame in that link.
    fn body(
        &mut self,
        body: &Element,
        parent: &str,
        offset: Transform,
        inherited: &str,
    ) -> Result<()> {
        let name = body
            .attr("name")
            .context("robot bodies need names")?
            .to_string();
        let class = body.attr("childclass").unwrap_or(inherited).to_string();
        let a = Attrs(body.attrs.clone());
        let frame = offset.mul(&self.compiler.frame(&a)?);
        // Each joint turns about its anchor in the frame the previous joints left behind, so the
        // body becomes a chain: joint i's frame sits at anchor i, the body frame at -anchor.
        let joints: Vec<&Element> = body
            .children
            .iter()
            .filter(|c| matches!(c.tag.as_str(), "joint" | "freejoint"))
            .collect();
        let (mut link, mut origin, mut anchor) = (parent.to_string(), frame, Vec3::ZERO);
        for (i, j) in joints.iter().enumerate() {
            let ja = Attrs(self.defaults.resolve(j, &class)?);
            let joint_name = ja
                .get("name")
                .map(str::to_string)
                .unwrap_or_else(|| format!("{name}_joint{i}"));
            let pos = ja.vec3("pos")?.unwrap_or(Vec3::ZERO);
            let last = i + 1 == joints.len();
            let child = if last && pos == Vec3::ZERO {
                name.clone()
            } else {
                format!("{name}/{joint_name}")
            };
            let kind_name = if j.tag == "freejoint" {
                "free"
            } else {
                ja.get("type").unwrap_or("hinge")
            };
            let range = ja.floats("range")?.unwrap_or_else(|| vec![0.0, 0.0]);
            ensure!(
                range.len() == 2,
                "joint '{joint_name}' range needs 2 numbers"
            );
            let limited = match ja.get("limited").unwrap_or("auto") {
                "true" => true,
                "false" => false,
                _ => ja.get("range").is_some() && range[0] < range[1],
            };
            let (kind, lower, upper) = match (kind_name, limited) {
                ("hinge", true) => (
                    JointType::Revolute,
                    self.compiler.angle(range[0]),
                    self.compiler.angle(range[1]),
                ),
                ("hinge", false) => (JointType::Continuous, 0.0, 0.0),
                ("slide", true) => (JointType::Prismatic, range[0], range[1]),
                ("slide", false) => bail!("slide joint '{joint_name}' needs a range"),
                // A ball joint's range is [0, largest rotation angle].
                ("ball", true) => (JointType::Ball, 0.0, self.compiler.angle(range[1])),
                ("ball", false) => (JointType::Ball, 0.0, f32::INFINITY),
                ("free", _) => (JointType::Floating, f32::NAN, f32::NAN),
                (other, _) => bail!("joint '{joint_name}' has unsupported type '{other}'"),
            };
            let scalar = |name: &str| -> Result<f32> {
                Ok(ja
                    .floats(name)?
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0.0))
            };
            let spring_ref = scalar("springref")?;
            let force_range = ja.floats("actuatorfrcrange")?;
            let force_limited = match ja.get("actuatorfrclimited").unwrap_or("auto") {
                "auto" => force_range.is_some(),
                v => boolean("actuatorfrclimited", v)?,
            };
            let torque = match force_range {
                Some(r) if force_limited && r.len() == 2 && r[0] <= r[1] => [r[0], r[1]],
                _ => UNLIMITED,
            };
            self.links.push(LinkDesc {
                name: child.clone(),
                ..Default::default()
            });
            self.joints.push(JointDesc {
                name: joint_name,
                kind,
                parent: link.clone(),
                child: child.clone(),
                origin: origin.mul(&Transform {
                    rot: Mat3::IDENTITY,
                    trans: pos - anchor,
                }),
                axis: ja.vec3("axis")?.unwrap_or(Vec3::Z).normalize(),
                lower,
                upper,
                max_velocity: f32::INFINITY,
                max_acceleration: f32::INFINITY,
                max_jerk: f32::INFINITY,
                mimic: None,
                // Set once the actuators are read.
                actuated: false,
                stiffness: scalar("stiffness")?,
                spring_ref: if kind_name == "slide" {
                    spring_ref
                } else {
                    self.compiler.angle(spring_ref)
                },
                torque,
                armature: scalar("armature")?,
            });
            (link, origin, anchor) = (child, Transform::IDENTITY, pos);
        }
        if joints.is_empty() || anchor != Vec3::ZERO {
            self.links.push(LinkDesc {
                name: name.clone(),
                ..Default::default()
            });
            self.joints.push(JointDesc::fixed(
                &format!("{name}_frame"),
                &link,
                &name,
                origin.mul(&translation(-anchor)),
            ));
        }
        let mass = self.mass(body, &class)?;
        let desc = self
            .links
            .iter_mut()
            .rev()
            .find(|l| l.name == name)
            .expect("added above");
        desc.mass = mass;
        for g in body.children("geom") {
            if let Some((true, shape)) = self.geom(g, &class)? {
                let desc = self
                    .links
                    .iter_mut()
                    .rev()
                    .find(|l| l.name == name)
                    .expect("added above");
                desc.collision.push(shape);
            }
        }
        for site in body.children("site") {
            let a = Attrs(self.defaults.resolve(site, &class)?);
            let Some(site) = a.get("name") else {
                continue;
            };
            let origin = match a.floats("fromto")? {
                Some(ends) => segment(&ends)?.0,
                None => self.compiler.frame(&a)?,
            };
            self.frames.push(FrameDesc {
                name: site.to_string(),
                link: name.clone(),
                origin,
            });
        }
        for child in body.children("body") {
            self.body(child, &name, Transform::IDENTITY, &class)?;
        }
        Ok(())
    }

    /// A body's mass in its frame: its `<inertial>`, or where MuJoCo takes it from its geoms
    /// (`inertiafromgeom`), those, read where masses are asked for; at least `boundmass`.
    fn mass(&self, body: &Element, class: &str) -> Result<LinkMass> {
        if let Some(rule) = self.compiler.rescaled {
            return Ok(LinkMass::Unknown(format!(
                "the compiler's {rule} changes every body's mass"
            )));
        }
        let inertial = body.children("inertial").next();
        let from_geoms = self
            .compiler
            .inertia_from_geoms
            .unwrap_or_else(|| inertial.is_none());
        let least = self.compiler.bound_mass;
        // Without geoms that weigh, MuJoCo keeps the body's `<inertial>`.
        if from_geoms && let Some(mass) = self.geoms_mass(body, class)? {
            return Ok(mass);
        }
        let Some(i) = inertial else {
            return Ok(if least > 0.0 {
                LinkMass::Given(Inertial {
                    mass: least,
                    ..Inertial::MASSLESS
                })
            } else {
                LinkMass::Massless
            });
        };
        let a = Attrs(i.attrs.clone());
        let mass = a
            .floats("mass")?
            .and_then(|m| m.first().copied())
            .context("<inertial> without a mass")?;
        let frame = self.compiler.frame(&a)?;
        let inertia = match (a.floats("diaginertia")?, a.floats("fullinertia")?) {
            (Some(d), None) if d.len() == 3 => {
                let diagonal = Mat3::from_diagonal(Vec3::new(d[0], d[1], d[2]));
                frame.rot * diagonal * frame.rot.transpose()
            }
            // In the body's axes: MuJoCo turns the inertial frame to its principal axes.
            (None, Some(f)) if f.len() == 6 => Mat3::from_cols(
                Vec3::new(f[0], f[3], f[4]),
                Vec3::new(f[3], f[1], f[5]),
                Vec3::new(f[4], f[5], f[2]),
            ),
            _ => bail!("<inertial> needs diaginertia (3 numbers) or fullinertia (6)"),
        };
        Ok(LinkMass::Given(Inertial {
            mass: mass.max(least),
            centre_of_mass: frame.trans,
            inertia,
        }))
    }

    /// A body's mass as MuJoCo takes it from its geoms: each a solid of its `mass` or its
    /// `density` (1000 kg/m³ by default), of the geoms in the groups that weigh
    /// (`inertiagrouprange`). A mesh weighs as its convex hull (`inertia="convex"`), as itself
    /// (`"exact"`), or by MuJoCo's default (`"legacy"`), which is the mesh's own where it is
    /// convex and overestimates it where not: unknown there, as where a geom's mass is spread
    /// otherwise (`shellinertia`, `inertia="shell"`). `None` where no geom weighs.
    fn geoms_mass(&self, body: &Element, class: &str) -> Result<Option<LinkMass>> {
        let mut solids = vec![];
        for g in body.children("geom") {
            let a = Attrs(self.defaults.resolve(g, class)?);
            let group = a.get("group").map_or(Ok(0), str::parse::<i64>)?;
            if group < self.compiler.weighed[0] || group > self.compiler.weighed[1] {
                continue;
            }
            if a.get("shellinertia") == Some("true") {
                return Ok(Some(LinkMass::Unknown(
                    "a geom with shellinertia".to_string(),
                )));
            }
            let mode = a.get("mesh").map(|mesh| (mesh, self.solids.get(mesh)));
            let (exact, convex_only) = match mode {
                None => (false, false),
                Some((_, None)) => (false, true),
                Some((_, Some(m))) if m == "legacy" => (false, true),
                Some((_, Some(m))) if m == "convex" => (false, false),
                Some((_, Some(m))) if m == "exact" => (true, false),
                Some((mesh, Some(m))) => {
                    return Ok(Some(LinkMass::Unknown(format!(
                        "mesh '{mesh}' with inertia=\"{m}\""
                    ))));
                }
            };
            let scalar = |name: &str| -> Result<Option<f32>> {
                Ok(a.floats(name)?.and_then(|v| v.first().copied()))
            };
            let (mass, density) = (scalar("mass")?, scalar("density")?.unwrap_or(1000.0));
            if let Some((_, mut shape)) = self.geom(g, class)? {
                // The mesh itself, not the hull it collides as.
                if exact && let Geometry::ConvexHull(mesh) = shape.geometry {
                    shape.geometry = *mesh;
                }
                solids.push(Solid {
                    shape,
                    density,
                    mass,
                    convex_only,
                });
            }
        }
        let least = self.compiler.bound_mass;
        Ok((!solids.is_empty()).then_some(LinkMass::Solids { solids, least }))
    }

    /// Adds the collision geometry of a jointless body subtree to the scene, named for the body.
    fn static_body(&mut self, body: &Element, parent: Transform, inherited: &str) -> Result<()> {
        let attrs = Attrs(body.attrs.clone());
        let frame = parent.mul(&self.compiler.frame(&attrs)?);
        let name = attrs.get("name").unwrap_or_default().to_string();
        let shapes = self.shapes(body, frame, inherited)?;
        self.scene
            .extend(shapes.into_iter().map(|shape| (name.clone(), shape)));
        Ok(())
    }

    /// A top-level body that moves as one piece, if it is one and has a name: no joint in its
    /// subtree but a free joint of its own, or none on a mocap body.
    fn moving_body(&self, body: &Element) -> Result<Option<BodyDesc>> {
        let class = body.attr("childclass").unwrap_or("main");
        let joints: Vec<&Element> = body
            .children
            .iter()
            .filter(|c| matches!(c.tag.as_str(), "joint" | "freejoint"))
            .collect();
        let moves = match joints.as_slice() {
            [] => boolean("mocap", body.attr("mocap").unwrap_or("false"))?,
            [j] if j.tag == "freejoint" => true,
            [j] => Attrs(self.defaults.resolve(j, class)?).get("type") == Some("free"),
            _ => false,
        };
        if !moves || body.children("body").any(has_joint) {
            return Ok(None);
        }
        let Some(name) = body.attr("name") else {
            return Ok(None);
        };
        // MuJoCo moves the frame of a free body without children to its inertial frame where
        // `<freejoint align>` says so, or the compiler's `alignfree` when it says nothing.
        let childless = body.children("body").next().is_none();
        let aligned = match joints.first() {
            Some(j) if childless => match j.attr("align").filter(|_| j.tag == "freejoint") {
                Some("true") => Some(r#"align="true" on its <freejoint>"#),
                Some("false") => None,
                _ => self
                    .compiler
                    .alignfree
                    .then_some(r#"<compiler alignfree="true"/>"#),
            },
            _ => None,
        };
        Ok(Some(BodyDesc {
            name: name.to_string(),
            frame: self.compiler.frame(&Attrs(body.attrs.clone()))?,
            shapes: self.shapes(body, Transform::IDENTITY, "main")?,
            aligned,
        }))
    }

    /// The collision shapes of a jointless body subtree, `frame` being the body's frame in the
    /// one they are wanted in.
    fn shapes(&self, body: &Element, frame: Transform, inherited: &str) -> Result<Vec<Shape>> {
        let class = body.attr("childclass").unwrap_or(inherited).to_string();
        let mut out = vec![];
        for g in body.children("geom") {
            if let Some((true, shape)) = self.geom(g, &class)? {
                out.push(Shape {
                    origin: frame.mul(&shape.origin),
                    geometry: shape.geometry,
                });
            }
        }
        for child in body.children("body") {
            let child_frame = frame.mul(&self.compiler.frame(&Attrs(child.attrs.clone()))?);
            out.extend(self.shapes(child, child_frame, &class)?);
        }
        Ok(out)
    }

    /// A geom as (collides, shape in its body frame); `None` for kinds without volume.
    fn geom(&self, g: &Element, class: &str) -> Result<Option<(bool, Shape)>> {
        let a = Attrs(self.defaults.resolve(g, class)?);
        let kind = a.get("type").unwrap_or("sphere");
        let size = a.floats("size")?.unwrap_or_default();
        let size_at = |i: usize| {
            size.get(i)
                .copied()
                .with_context(|| format!("{kind} geom needs size[{i}]"))
        };
        let collides = |name: &str| {
            a.get(name)
                .map_or(Ok(1), |v| v.parse::<i64>())
                .map(|v| v != 0)
        };
        let collision = collides("contype")? || collides("conaffinity")?;
        let mut origin = self.compiler.frame(&a)?;
        // `fromto` replaces the frame: centered on the segment, z along it.
        let mut half_length = None;
        if let Some(ends) = a.floats("fromto")? {
            let (frame, half) = segment(&ends)?;
            origin = frame;
            half_length = Some(half);
        }
        let geometry = match kind {
            "sphere" => Geometry::Sphere {
                radius: size_at(0)?,
            },
            "capsule" => Geometry::Capsule {
                radius: size_at(0)?,
                half_length: half_length.map_or_else(|| size_at(1), Ok)?,
            },
            "cylinder" => Geometry::Cylinder {
                radius: size_at(0)?,
                half_length: half_length.map_or_else(|| size_at(1), Ok)?,
            },
            "box" => match half_length {
                Some(h) => Geometry::Box {
                    half: Vec3::new(size_at(0)?, size_at(1)?, h),
                },
                None => Geometry::Box {
                    half: Vec3::new(size_at(0)?, size_at(1)?, size_at(2)?),
                },
            },
            "ellipsoid" => Geometry::Ellipsoid {
                radii: Vec3::new(size_at(0)?, size_at(1)?, size_at(2)?),
            },
            "plane" => Geometry::Plane,
            "mesh" => {
                let name = a.get("mesh").context("mesh geom without mesh")?;
                let (path, scale) = self
                    .meshes
                    .get(name)
                    .with_context(|| format!("unknown mesh '{name}'"))?;
                Geometry::ConvexHull(Box::new(Geometry::Mesh {
                    path: path.clone(),
                    scale: *scale,
                }))
            }
            other => bail!("geom type '{other}' is not supported"),
        };
        Ok(Some((collision, Shape { origin, geometry })))
    }

    /// `<equality><joint joint1 joint2 polycoef>`: joint1 = c0 + c1 * joint2.
    fn mimic(&mut self, eq: &Element) -> Result<()> {
        let follower = eq.attr("joint1").context("joint equality without joint1")?;
        let leader = eq
            .attr("joint2")
            .context("joint equalities fixing a joint are not supported; lock it instead")?;
        let c = Attrs(eq.attrs.clone())
            .floats("polycoef")?
            .unwrap_or_else(|| vec![0.0, 1.0, 0.0, 0.0, 0.0]);
        ensure!(c.len() == 5, "joint equality polycoef needs 5 numbers");
        let joint = self
            .joints
            .iter_mut()
            .find(|j| j.name == follower)
            .with_context(|| format!("unknown joint '{follower}'"))?;
        joint.mimic = Some(Mimic {
            joint: leader.to_string(),
            curve: Curve([c[0], c[1], c[2], c[3], c[4]]),
        });
        Ok(())
    }
}

/// The frame of a `fromto` segment, centered on it with z along it, and its half length.
fn segment(ends: &[f32]) -> Result<(Transform, f32)> {
    ensure!(ends.len() == 6, "fromto needs 6 numbers");
    let (from, to) = (
        Vec3::new(ends[0], ends[1], ends[2]),
        Vec3::new(ends[3], ends[4], ends[5]),
    );
    let along = to - from;
    let frame = Transform {
        rot: Mat3::from_quat(Quat::from_rotation_arc(Vec3::Z, along.normalize())),
        trans: 0.5 * (from + to),
    };
    Ok((frame, 0.5 * along.length()))
}

/// An MJCF boolean attribute.
fn boolean(name: &str, value: &str) -> Result<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        other => bail!("'{name}' must be true or false, got '{other}'"),
    }
}

fn translation(t: Vec3) -> Transform {
    Transform {
        rot: Mat3::IDENTITY,
        trans: t,
    }
}

/// The elements of `<actuator>` that a class's defaults share: MuJoCo keeps one actuator default
/// per class, which each of these sets.
const ACTUATORS: [&str; 9] = [
    "general",
    "motor",
    "position",
    "velocity",
    "intvelocity",
    "damper",
    "cylinder",
    "muscle",
    "adhesion",
];

impl Defaults {
    /// An actuator's attributes over its class's actuator defaults, which every kind of actuator
    /// shares.
    fn resolve_actuator(&self, el: &Element) -> Result<Vec<(String, String)>> {
        let class = el.attr("class").unwrap_or("main");
        let mut chain = vec![class.to_string()];
        while let Some(p) = self.parent.get(chain.last().expect("starts with a class")) {
            chain.push(p.clone());
        }
        ensure!(
            class == "main" || self.parent.contains_key(class),
            "unknown default class '{class}'"
        );
        let mut out: Vec<(String, String)> = vec![];
        for c in chain.iter().rev() {
            for tag in ACTUATORS {
                let given = self.attrs.get(&(c.clone(), tag.to_string()));
                for (k, v) in given.into_iter().flatten() {
                    set(&mut out, k, v);
                }
            }
        }
        for (k, v) in &el.attrs {
            set(&mut out, k, v);
        }
        Ok(out)
    }
}
