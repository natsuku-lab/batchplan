//! Grasps of what cameras see: a parallel gripper's grasps from points on an object's surfaces and
//! the normals out of them, whatever its shape.

use batchplan::glam::Vec3;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::device::Device;
use crate::error::OrRaise;
use crate::field::{self, Field, tuple_field, value_class};
use crate::robot::Gripper;
use crate::sdf::{DepthImage, RobotMask};
use crate::world::{Pose, Screw};

value_class! {
    /// Points on the surfaces seen and the normals out of them, in one frame: what `grasps_on`
    /// finds grasps on, and `rests_on` and `falls_into` set objects down on.
    Surface(batchplan::Surface) {
        /// Points on surfaces `(n, 3)`, in meters.
        points: Vec<Vec3>,
        /// Per point, the unit normal out of its surface, toward where it was seen from, or zero
        /// where how the surface faces is not known, `(n, 3)`. Only the object's are read.
        normals: Vec<Vec3>,
        /// Per point, whether it lies on the object to grasp (`bool`): grasps close on the
        /// object's points alone, and nothing else may lie between the fingers. Empty: every
        /// point does.
        object: Vec<bool>,
        /// Per point, where it was seen from (the camera's position), `(n, 3)`: the ray from there
        /// to the point crossed empty space, which `SurfaceGraspOptions.shell` reads. Not finite
        /// where it is not known; empty: not known for any point.
        seen_from: Vec<Vec3>,
    }
    methods {
        /// The surface of `points` `(n, 3)` with `normals` `(n, 3)`, every point the object's and
        /// where each was seen from not known, but for what `changes` names.
        #[new]
        #[pyo3(signature = (points, normals, **changes))]
        fn new(
            points: &Bound<'_, PyAny>,
            normals: &Bound<'_, PyAny>,
            changes: Option<&Bound<'_, PyDict>>,
        ) -> PyResult<Self> {
            let surface = batchplan::Surface {
                points: Vec::from_py(points)?,
                normals: Vec::from_py(normals)?,
                ..Default::default()
            };
            Ok(Self(Self::changed(surface, changes)?))
        }

        /// What one depth image sees: a point for each reading off the robot (`robot`, the
        /// image's `RobotMask`, or `None`), seen from the camera, and for each that shows the
        /// object (`object`, flags `(height, width)`; empty: every pixel does), the normal of the
        /// plane through the readings within `radius` of it (meters; about a fingertip's patch,
        /// 5 mm), toward the camera. The image's rows are read on the device's threads.
        #[staticmethod]
        fn from_depth(
            py: Python<'_>,
            device: &Device,
            image: &DepthImage,
            object: &Bound<'_, PyAny>,
            robot: Option<&RobotMask>,
            radius: f32,
        ) -> PyResult<Self> {
            let numpy = py.import("numpy")?;
            let size: usize = numpy.call_method1("size", (object,))?.extract()?;
            let object = match size {
                0 => vec![],
                _ => crate::sdf::image_flags(object, image.shape(), "object")?,
            };
            let (image, mask) = (image.image(), robot.map(RobotMask::mask));
            py.detach(|| {
                batchplan::Surface::from_depth(&device.device, &image, &object, mask, radius)
            })
            .or_raise()
            .map(Self)
        }

        /// The surface `points` `(n, 3)` lie on, all of them the object's, as seen from
        /// `seen_from`: each with the normal of the plane through the points within `radius` of
        /// it, toward `seen_from`. A cloud fused from several views and given one place reads as
        /// one camera's view: grasp it with `shell=None`.
        #[staticmethod]
        fn from_points(
            py: Python<'_>,
            points: &Bound<'_, PyAny>,
            seen_from: &Bound<'_, PyAny>,
            radius: f32,
        ) -> PyResult<Self> {
            let points = Vec::<Vec3>::from_py(points)?;
            let seen_from = Vec3::from_py(seen_from)?;
            py.detach(|| batchplan::Surface::from_points(&points, seen_from, radius))
                .or_raise()
                .map(Self)
        }

        /// Points over the surfaces of known `shapes` (`Obstacle`s), each with the unit normal
        /// out of its shape, every point of a surface within half of `spacing` of one: for
        /// `rests_on` and `falls_into`, `RestOptions().touching`, the cells they read the support
        /// in, so every cell over a top holds one. Too many points in all is an `InputError`. A
        /// point inside another of the shapes is left out, and a distance grid's surface is where
        /// its distance is zero. Every point is the object's; where it was seen from is not known.
        #[staticmethod]
        fn from_shapes(
            py: Python<'_>,
            shapes: &Bound<'_, PyAny>,
            spacing: f32,
        ) -> PyResult<Self> {
            let shapes = Vec::<batchplan::Obstacle>::from_py(shapes)?;
            py.detach(|| batchplan::Surface::from_shapes(&shapes, spacing))
                .or_raise()
                .map(Self)
        }

        /// A copy with `other`'s points after this surface's: two views of one scene as one
        /// surface (Rust's `Surface::join`, which adds them in place). Where one of the two says
        /// which of its points are the object's and the other does not, every point of the other
        /// is; where one says where its points were seen from and the other does not, the other's
        /// are not known (infinite).
        fn join(&self, other: &Self) -> Self {
            let mut joined = self.0.clone();
            joined.join(other.0.clone());
            Self(joined)
        }

        /// This surface moved rigidly by `by`: every point, normal and place it was seen from, as
        /// a thing seen where it stood is where a hand has carried it.
        fn moved(&self, by: &Pose) -> PyResult<Self> {
            self.0.moved(by.0).or_raise().map(Self)
        }

        fn __eq__(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
}

tuple_field!(batchplan::Surface);

/// A grasp `grasps_on` found.
#[pyclass(module = "batchplan", frozen)]
#[derive(Clone)]
pub(crate) struct Grasp(batchplan::Grasp);

#[pymethods]
impl Grasp {
    /// The hand's IK frame in the surface's frame: between the fingertips, its z axis out of the
    /// hand and its y axis along the closing direction.
    #[getter]
    fn pose(&self) -> Pose {
        Pose(self.0.pose)
    }

    /// Where the fingers press, `(2, 3)`, in the surface's frame: the first on the side the
    /// frame's y axis points from.
    #[getter]
    fn contacts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.contacts.to_vec().to_py(py)
    }

    /// Whether one of the two contacts was not seen (`SurfaceGraspOptions.shell`): it is where
    /// the cameras saw past the wall, so the wall ends at or before it.
    #[getter]
    fn one_sided(&self) -> bool {
        self.0.one_sided
    }

    /// How far apart the fingers come in to it (meters): `Gripper.opening`, or less where they
    /// may come in narrower (`SurfaceGraspOptions.narrow`). Hold it there for a pick:
    /// `Hold.at_opening(pose, grasp.opening, gripper)`.
    #[getter]
    fn opening(&self) -> f64 {
        field::shortest(self.0.opening)
    }

    /// How far apart the two points it closes on are (meters): what the fingers close to, or for
    /// a one-sided grasp the most they may.
    #[getter]
    fn width(&self) -> f64 {
        field::shortest(self.0.width())
    }

    /// How far it closes across what no camera saw (meters): its width where it is one-sided, 0
    /// where both contacts were seen. As a `Hold.cost`, a pick's plans come those closing on two
    /// seen patches first.
    #[getter]
    fn unseen_span(&self) -> f64 {
        field::shortest(self.0.unseen_span())
    }

    /// Whether a ball at `at` (the surface's frame) of `radius` lies wholly in the gap this grasp
    /// closes, clear of every sphere of the hand at its opening. Pass the gripper `grasps_on`
    /// found it with.
    fn closes_on(&self, gripper: &Gripper, at: &Bound<'_, PyAny>, radius: f32) -> PyResult<bool> {
        Ok(self.0.closes_on(&gripper.0, Vec3::from_py(at)?, radius))
    }

    /// The moment about `screw`'s line that the grasp's two fingertips can give what they hold,
    /// for each newton each presses with (meters): what turning it about the line asks of the
    /// grip, to order grips for a `turn` by. It reads the gripper's friction and the options'
    /// `contact` (`SurfaceGraspOptions()` if not given).
    #[pyo3(signature = (screw, gripper, options = None))]
    fn moment(
        &self,
        screw: &Screw,
        gripper: &Gripper,
        options: Option<&SurfaceGraspOptions>,
    ) -> f64 {
        let options = options.map(|o| o.0).unwrap_or_default();
        field::shortest(self.0.moment(&screw.0, &gripper.0, &options))
    }

    fn __repr__(&self) -> String {
        format!(
            "Grasp(pose={:?}, width={} m, opening={} m, one_sided={})",
            self.0.pose,
            self.0.width(),
            self.0.opening,
            self.0.one_sided
        )
    }
}

impl Field for batchplan::Grasp {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(Bound::new(py, Grasp(*self))?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(value.cast::<Grasp>()?.get().0)
    }
}

tuple_field!(batchplan::Grasp, Vec<batchplan::Grasp>);

value_class! {
    /// How `grasps_on` proposes grasps of what cameras see for a parallel gripper whose IK frame
    /// lies between its fingertips, its z axis out of the hand and its y axis along the closing
    /// direction. The gripper gives the widths, the pads' friction and the hand's spheres.
    SurfaceGraspOptions(batchplan::SurfaceGraspOptions) {
        /// The directions each pair of patches is grasped from around the line between them: 8.
        turns: usize,
        /// A height the hand's frame and its open fingers stay above, in the surface's frame
        /// (meters): the top of the table the object stands on, and room to spare. `None` for
        /// no floor.
        floor: Option<f32>,
        /// The least of the fingers that stays on the patches they close on where the hand is
        /// drawn back to stay clear (meters): 1 cm.
        overlap: f32,
        /// The radius of the patch a fingertip presses on (meters): 5 mm.
        contact: f32,
        /// How far the hand comes in straight along its z axis to a grasp, a way that must be
        /// clear of what was seen (meters): 10 cm, a pick's `approach`.
        approach: f32,
        /// The thickest wall seen from one side only that a grasp may close across (meters):
        /// `math.inf`, a wall as thick as the gripper grasps; 1.5 cm suits a bowl's rim seen from
        /// above. `None` closes only on patches seen from both sides.
        shell: Option<f32>,
        /// Whether the fingers may come in less open than the gripper's opening, for a gripper
        /// whose jaws slide (`Gripper.sliding`): `False`. Each grasp then says its
        /// `Grasp.opening`.
        narrow: bool,
        /// A point to grip near, in the surface's frame: `None`. With one, within each tier the
        /// pairs whose middles lie nearest it come first. It orders the grasps and finds no
        /// others.
        near: Option<Vec3>,
        /// A point to enclose between the pads: `None`. With one, after the ordinary grasps come
        /// approaches about nearby contact pairs whose fingers close on it, then shallower
        /// insertions of grasps that enclose it.
        close_on: Option<Vec3>,
        /// How far the hand's spheres stay from what they do not close on, on their way in and
        /// at the grasp (meters): 0. 2.5 mm suits a world of distance grids a few millimeters
        /// fine.
        clearance: f32,
        /// Whether, within each turn, grasps whose fingers close onto their patches before they
        /// meet any other part of what was seen of the object come first: `True`.
        first_touch: bool,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }

        /// `grasps` ordered by the moment their fingertips can exert about this turn's axis,
        /// greatest first, with `gripper`'s friction and these options' `contact`
        /// (`Grasp.moment`), equal moments in the order given: Rust's `order_for_turn`, which
        /// orders them in place. `screw` is the measured screw in the grasps' frame, or `None` to
        /// turn each hand about its own z axis.
        #[pyo3(signature = (gripper, grasps, screw = None))]
        fn order_for_turn<'py>(
            &self,
            py: Python<'py>,
            gripper: &Gripper,
            grasps: &Bound<'_, PyAny>,
            screw: Option<&Screw>,
        ) -> PyResult<Bound<'py, PyAny>> {
            let mut grasps = Vec::<batchplan::Grasp>::from_py(grasps)?;
            self.0.order_for_turn(&gripper.0, &mut grasps, screw.map(|s| s.0));
            grasps.to_py(py)
        }
    }
}

/// Grasps on each of `surfaces` for `gripper`, one of the hands of `device`'s robot: per surface,
/// a tuple of `Grasp` in an order whose first few are worth trying first. Each pair of patches the
/// hand can close on, no farther apart than the gripper's capacity, is grasped from `turns`
/// directions around its closing line, wherever the hand and its straight way in are clear of
/// every point and over the `floor`. Build the gripper from the robot the device runs. The
/// surfaces run on the device's threads. `SurfaceGraspOptions()` if not given.
#[pyfunction]
#[pyo3(signature = (device, gripper, surfaces, options = None))]
pub(crate) fn grasps_on<'py>(
    py: Python<'py>,
    device: &Device,
    gripper: &Gripper,
    surfaces: &Bound<'_, PyAny>,
    options: Option<&SurfaceGraspOptions>,
) -> PyResult<Bound<'py, PyAny>> {
    let surfaces = Vec::<batchplan::Surface>::from_py(surfaces)?;
    let options = options.map(|o| o.0).unwrap_or_default();
    let grasps = py
        .detach(|| batchplan::grasps_on(&device.device, &gripper.0, &surfaces, &options))
        .or_raise()?;
    grasps.to_py(py)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Surface>()?;
    m.add_class::<Grasp>()?;
    m.add_class::<SurfaceGraspOptions>()?;
    m.add_function(wrap_pyfunction!(grasps_on, m)?)?;
    Ok(())
}
