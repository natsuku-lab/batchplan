//! Draw each tool and part in its own frame. Log only changing poses during playback.

use anyhow::{Context, Result};
use batchplan::glam::Vec3;
use batchplan::{Obstacle, ObstacleId, Shape};
use rerun::RecordingStream;

use super::arm::{self, Arm, Stock};
use super::motion::Cycle;

fn finish(name: &str) -> rerun::Color {
    let rgb = match name {
        "input" => [37, 91, 158],
        "contact" => [237, 86, 122],
        "board" | "nest" | "guide" => [9, 132, 104],
        "base" | "upper" | "forearm" | "tray" => [225, 230, 227],
        "titanium" | "stop" | "toe" | "rail" | "quill" | "shoe" | "rim" | "front_jaw"
        | "back_jaw" => [164, 181, 193],
        "orange" | "divider" | "dispenser" => [244, 126, 49],
        "ink" | "battery" | "speaker" | "wrist" | "camera" => [34, 41, 54],
        "plate" => [62, 75, 91],
        _ => [95, 109, 125],
    };
    rerun::Color::from_rgb(rgb[0], rgb[1], rgb[2])
}

fn solids(rec: &RecordingStream, root: &str, stock: &Stock, color: rerun::Color) -> Result<()> {
    let mut boxes = vec![];
    let mut casting = None;
    let (mut centers, mut radii, mut lengths) = (vec![], vec![], vec![]);
    for (i, shape) in stock.shapes.iter().enumerate() {
        if let Shape::Cylinder {
            radius,
            half_height,
        } = shape.shape
        {
            centers.push(shape.pose.position.to_array());
            radii.push(radius);
            lengths.push(2.0 * half_height);
        } else if matches!(stock.name.as_str(), "upper" | "forearm")
            && let Shape::Cuboid { mut half_extents } = shape.shape
        {
            // Rounded castings inside the rectangular envelopes used for planning.
            half_extents.x -= half_extents.y;
            let p = shape.pose.position;
            casting = Some(Obstacle::cuboid(p, half_extents));
            for x in [-half_extents.x, half_extents.x] {
                centers.push((p + x * Vec3::X).to_array());
                radii.push(half_extents.y);
                lengths.push(2.0 * half_extents.z);
            }
        } else {
            boxes.push((i, shape));
        }
    }
    if let Some(link) = &casting {
        boxes.push((0, link));
    }
    if !boxes.is_empty() {
        rec.log_static(format!("{root}/stock"), &crate::boxes(&boxes, |_| color))?;
    }
    if !centers.is_empty() {
        let cylinders = rerun::Cylinders3D::from_lengths_and_radii(lengths, radii)
            .with_centers(centers)
            .with_colors([color])
            .with_fill_mode(rerun::FillMode::Solid);
        rec.log_static(format!("{root}/round"), &cylinders)?;
    }
    Ok(())
}

/// Bearing covers, the wrist collar and the two barrel clamps, in drawing units.
fn fittings(rec: &RecordingStream, path: &str, link: &str) -> Result<()> {
    let bands: &[(f32, f32, f32, f32, &str)] = match link {
        "base" => &[
            (0.0, 180.0, 109.0, 18.0, "ink"),
            (0.0, 177.0, 110.0, 5.0, "orange"),
        ],
        "upper" => &[
            (0.0, 250.0, 68.0, 6.0, "titanium"),
            (220.0, 254.0, 78.0, 16.0, "ink"),
            (220.0, 258.0, 79.0, 4.0, "orange"),
        ],
        "forearm" => &[
            (0.0, 332.0, 65.0, 5.0, "ink"),
            (190.0, 262.0, 59.0, 8.0, "orange"),
            (190.0, 333.0, 59.0, 4.0, "orange"),
        ],
        "wrist" => &[
            (0.0, 58.0, 41.0, 10.0, "titanium"),
            (0.0, 63.0, 42.0, 3.0, "orange"),
        ],
        "dispenser" => &[(0.0, 40.0, 16.5, 6.0, "ink"), (0.0, 92.0, 16.5, 6.0, "ink")],
        _ => return Ok(()),
    };
    let rings = rerun::Cylinders3D::from_lengths_and_radii(
        bands.iter().map(|b| b.3 / 1000.0),
        bands.iter().map(|b| b.2 / 2000.0),
    )
    .with_centers(bands.iter().map(|b| arm::mm([b.0, 0.0, b.1]).to_array()))
    .with_colors(bands.iter().map(|b| finish(b.4)))
    .with_fill_mode(rerun::FillMode::Solid);
    rec.log_static(format!("{path}/fittings"), &rings)?;
    Ok(())
}

/// The board's shields, pair of lenses and gold pins are visual detail inside the envelopes.
fn part(rec: &RecordingStream, root: &str, part: &Stock) -> Result<()> {
    let gold = rerun::Color::from_rgb(236, 185, 68);
    if part.name.starts_with('J') {
        rec.log_static(
            format!("{root}/housing"),
            &crate::boxes(
                &part.shapes[..5].iter().enumerate().collect::<Vec<_>>(),
                |_| finish("tray"),
            ),
        )?;
        let pins = (-3_i16..=3).flat_map(|i| {
            let x = f32::from(i) * 0.0027;
            [[x, 0.00405, 0.0108], [x, 0.00555, 0.01655]]
        });
        let sizes = [[0.0009, 0.0009, 0.0116], [0.0009, 0.0039, 0.0009]].repeat(7);
        rec.log_static(
            format!("{root}/pins"),
            &rerun::Boxes3D::from_centers_and_sizes(pins, sizes)
                .with_colors([gold])
                .with_fill_mode(rerun::FillMode::Solid),
        )?;
        return Ok(());
    }
    solids(rec, root, part, finish(&part.name))?;
    if part.name == "board" {
        let pads = (-12_i16..=12).map(|i| [f32::from(i) * 0.004, 0.008, 0.0025]);
        rec.log_static(
            format!("{root}/pads"),
            &rerun::Boxes3D::from_centers_and_sizes(pads, [[0.0018, 0.003, 0.0001]])
                .with_colors([gold])
                .with_fill_mode(rerun::FillMode::Solid),
        )?;
        let shields = [-0.041, -0.021, 0.0, 0.021, 0.041].map(|x| [x, -0.002, 0.0025]);
        rec.log_static(
            format!("{root}/shields"),
            &rerun::Boxes3D::from_centers_and_sizes(shields, [[0.016, 0.012, 0.0001]])
                .with_colors([finish("rail")])
                .with_fill_mode(rerun::FillMode::Solid),
        )?;
    } else if part.name == "camera" {
        rec.log_static(
            format!("{root}/lenses"),
            &rerun::Cylinders3D::from_lengths_and_radii([0.0001; 2], [0.008; 2])
                .with_centers([[-0.015, 0.004, 0.0045], [0.015, 0.004, 0.0045]])
                .with_colors([finish("rail")])
                .with_fill_mode(rerun::FillMode::Solid),
        )?;
    }
    Ok(())
}

pub(super) fn log(
    rec: &RecordingStream,
    origin: Vec3,
    arm: &Arm,
    cycle: &Cycle,
    index: usize,
) -> Result<()> {
    let root = format!("world/cell_{}", index + 1);
    rec.log_static(
        root.as_str(),
        &rerun::Transform3D::from_translation(origin.to_array()),
    )?;
    let cell = &cycle.cell;
    let hit = cycle.interference();
    let mut bench = vec![];
    let mut nest = vec![];
    for (id, shape) in cell.fixed.iter() {
        let shapes = match shape.name.as_deref() {
            Some("plate" | "rail") => &mut bench,
            _ => &mut nest,
        };
        shapes.push((id.0, shape));
    }
    for (key, items) in [("bench", bench), ("nest", nest)] {
        let boxes = crate::boxes(&items, |i| {
            if hit.is_some_and(|(_, id)| id == ObstacleId(i)) {
                finish("contact")
            } else {
                finish(cell.fixed[ObstacleId(i)].name.as_deref().unwrap_or(""))
            }
        });
        rec.log_static(format!("{root}/{key}"), &boxes)?;
    }
    for link in &arm.links {
        let path = format!("{root}/arm/{}", link.name);
        fittings(rec, &path, &link.name)?;
        solids(
            rec,
            &path,
            link,
            if hit.is_some_and(|(name, _)| link.name == name) {
                finish("contact")
            } else {
                finish(&link.name)
            },
        )?;
    }
    for shape in &cell.parts {
        part(rec, &format!("{root}/parts/{}", shape.name), shape)?;
    }
    let robot = arm.full.robot();
    for (k, s) in cycle.frames.iter().enumerate() {
        rec.set_duration_secs("time", s.time);
        let prev = k.checked_sub(1).map(|j| &cycle.frames[j]);
        for link in &arm.links {
            let pose = robot
                .link_pose(&s.q, &link.name)
                .context("unknown arm link")?;
            rec.log(
                format!("{root}/arm/{}", link.name),
                &crate::transform(&pose),
            )?;
        }
        for (i, p) in s.poses.iter().enumerate() {
            let path = format!("{root}/parts/{}", cell.parts[i].name);
            if prev.is_none_or(|old| old.poses[i] != *p) {
                rec.log(path.as_str(), &crate::transform(p))?;
            }
            let u = s.marks[i];
            if u > 0.0 && prev.is_none_or(|old| old.marks[i] != u) {
                rec.log(
                    format!("{path}/bead"),
                    &rerun::Boxes3D::from_centers_and_sizes(
                        [arm::mm([10.0 * (u - 1.0), -0.65, 5.68]).to_array()],
                        [arm::mm([20.0 * u, 9.0, 1.2]).to_array()],
                    )
                    .with_colors([finish("dispenser")])
                    .with_fill_mode(rerun::FillMode::Solid),
                )?;
            }
        }
    }
    Ok(())
}
