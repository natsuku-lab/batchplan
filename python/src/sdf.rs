//! Distance grids, depth images, robot masks and fused maps: what cameras see, as obstacles.

use std::cell::RefCell;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

use batchplan::glam::Vec3;
use numpy::{AllowTypeChange, PyArrayLike1};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::device::Device;
use crate::error::{InputError, OrRaise};
use crate::field::{self, Field, tuple_field, value_class};
use crate::robot::Robot;
use crate::world::{Distance, Obstacle, Pose, SdfOptions};

tuple_field!(batchplan::Held);

/// Points, `(n, 3)`, from any array-like of that shape.
impl Field for Vec<Vec3> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let flat: Vec<f32> = self.iter().flat_map(|p| p.to_array()).collect();
        field::array(py, &flat, &[self.len(), 3])
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let flat = field::rows(value, 3, "points")?;
        let points = flat.as_chunks::<3>().0.iter();
        Ok(points.map(|&p| Vec3::from_array(p)).collect())
    }
}

/// Flags, a `bool` array, from any array-like.
impl Field for Vec<bool> {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        field::array(py, self, &[self.len()])
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let numpy = value.py().import("numpy")?;
        let flat = numpy.call_method1("ravel", (value,))?;
        let flags: PyArrayLike1<'_, bool, AllowTypeChange> = flat.extract()?;
        Ok(flags.as_array().iter().copied().collect())
    }
}

/// Three coefficients, as `(c0, c1, c2)`.
impl Field for [f32; 3] {
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let items = self.map(field::shortest);
        Ok(PyTuple::new(py, items)?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let c = field::floats_of(value, 3, "three coefficients")?;
        Ok([c[0], c[1], c[2]])
    }
}

/// Indices from any array-like of integers, flattened in C order.
fn indices(value: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    let numpy = value.py().import("numpy")?;
    let flat = numpy.call_method1("ravel", (value,))?;
    let array: PyArrayLike1<'_, u32, AllowTypeChange> = flat.extract()?;
    Ok(array.as_array().iter().copied().collect())
}

/// A depth image's shape, `(height, width)`: an `InputError` naming `what` for any other.
fn image_shape(value: &Bound<'_, PyAny>, what: &str) -> PyResult<[usize; 2]> {
    let shape: Vec<usize> = value
        .py()
        .import("numpy")?
        .call_method1("shape", (value,))?
        .extract()?;
    match shape.as_slice() {
        &[height, width] => Ok([height, width]),
        _ => Err(InputError::new_err(format!(
            "{what} needs the shape (height, width), got {shape:?}"
        ))),
    }
}

/// Flags per pixel of an image of `[height, width]` pixels, from a `bool` array of exactly that
/// shape or a flat one of `height * width`: an `InputError` naming `what` for any other, so flags
/// given the wrong way round are refused rather than read across the image's rows.
pub(crate) fn image_flags(
    value: &Bound<'_, PyAny>,
    [height, width]: [usize; 2],
    what: &str,
) -> PyResult<Vec<bool>> {
    let shape: Vec<usize> = value
        .py()
        .import("numpy")?
        .call_method1("shape", (value,))?
        .extract()?;
    let pixels = height * width;
    if shape != [height, width] && shape != [pixels] {
        return Err(InputError::new_err(format!(
            "{what} needs the shape ({height}, {width}) or ({pixels},), got {shape:?}"
        )));
    }
    Vec::<bool>::from_py(value)
}

value_class! {
    /// Pinhole intrinsics of a depth camera, in pixels.
    Intrinsics(batchplan::Intrinsics) {
        /// Focal length along the image's rows.
        fx: f32,
        /// Focal length along its columns.
        fy: f32,
        /// The principal point's column.
        cx: f32,
        /// The principal point's row.
        cy: f32,
    }
    methods {
        #[new]
        fn new(fx: f32, fy: f32, cx: f32, cy: f32) -> Self {
            Self(batchplan::Intrinsics { fx, fy, cx, cy })
        }
    }
}

value_class! {
    /// What a depth camera's readings are held to before they are used (`DepthImage.filtered`):
    /// how far apart two neighbouring readings of one surface can lie.
    DepthFilter(batchplan::DepthFilter) {
        /// The camera's noise: a reading at depth `z` has a standard deviation of
        /// `noise[0] + noise[1] * z + noise[2] * z * z` (meters). A stereo camera's grows with the
        /// square of the depth, `(0, 0, e / (f * b))` for a disparity error of `e` pixels, a focal
        /// length of `f` pixels and a baseline of `b` meters; a time-of-flight camera's has the
        /// first two. Zeros for depth without noise.
        noise: [f32; 3],
        /// The most a surface is turned from square on to the rays that meet it for its readings
        /// to be taken as one surface's (radians): 80 degrees.
        steepest: f32,
        /// How many standard deviations of the difference between two readings noise alone is
        /// taken to reach: 4, which one pair in sixteen thousand exceeds.
        deviations: f32,
    }
    methods {
        #[new]
        #[pyo3(signature = (**changes))]
        fn new(changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
            Ok(Self(Self::changed(Default::default(), changes)?))
        }
    }
}

/// What `SdfGrid.from_depth` assumes about space hidden behind observed surfaces, and
/// `OccupancyMap.grid` about space no image has observed.
#[pyclass(module = "batchplan", frozen)]
pub(crate) enum Occlusion {
    /// Only observed surfaces are obstacles.
    Free(),
    /// Everything behind an observed surface, as seen from the camera, is solid, the robot's
    /// shadow included.
    Occupied(),
    /// As `Occupied`, except the space only the robot hides, or a shape the mask was given, which
    /// is free; in a map, space no image has hidden behind another surface either.
    OccupiedExceptRobotShadow(),
    /// Within `distance` (meters) behind an observed surface, in depth as seen from the camera,
    /// is solid; past it, the shadow of the robot and of the mask's shapes and pixels without a
    /// reading are free. In a map, space no image has observed is solid within `distance` of an
    /// occupied voxel, in any direction, and the robot's shadow is free.
    Band { distance: f64 },
}

impl Occlusion {
    fn rust(&self) -> batchplan::Occlusion {
        match *self {
            Self::Free() => batchplan::Occlusion::Free,
            Self::Occupied() => batchplan::Occlusion::Occupied,
            Self::OccupiedExceptRobotShadow() => batchplan::Occlusion::OccupiedExceptRobotShadow,
            #[expect(
                clippy::cast_possible_truncation,
                reason = "batchplan computes in f32; the nearest f32 is the value meant"
            )]
            Self::Band { distance } => batchplan::Occlusion::Band(distance as f32),
        }
    }
}

#[pymethods]
impl Occlusion {
    fn __repr__(&self) -> String {
        match self {
            Self::Free() => "Occlusion.Free()".to_owned(),
            Self::Occupied() => "Occlusion.Occupied()".to_owned(),
            Self::OccupiedExceptRobotShadow() => "Occlusion.OccupiedExceptRobotShadow()".to_owned(),
            Self::Band { distance } => format!("Occlusion.Band(distance={distance})"),
        }
    }
}

/// How much one image counts in a map (`OccupancyMap.with_weighing`).
#[pyclass(module = "batchplan", frozen, eq, eq_int, hash)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Weighing {
    /// Each image is evidence, weighed as OctoMap weighs it: a reading adds 0.85 to a voxel's
    /// log-odds and a ray through it takes 0.4, held within [-2, 3.5].
    Evidence,
    /// Each image decides what it sees: a voxel it reads a surface in is as surely occupied as a
    /// map holds anything, and a voxel its rays pass through as surely free.
    Latest,
}

/// One depth image: z distances in meters, `(height, width)`, with zero, negative or non-finite
/// values for pixels without a reading, its camera's pinhole `Intrinsics` and the camera's pose
/// (x right, y down, z forward, as in OpenCV) in the frame grids and maps are built in.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct DepthImage {
    depth: Vec<f32>,
    width: usize,
    intrinsics: batchplan::Intrinsics,
    camera: batchplan::Pose,
}

impl DepthImage {
    /// The image as the library takes it.
    pub(crate) fn image(&self) -> batchplan::DepthImage<'_> {
        batchplan::DepthImage {
            depth: &self.depth,
            width: self.width,
            intrinsics: self.intrinsics,
            camera: self.camera,
        }
    }

    fn height(&self) -> usize {
        self.depth.len() / self.width.max(1)
    }

    /// Its pixels, `[height, width]`.
    pub(crate) fn shape(&self) -> [usize; 2] {
        [self.height(), self.width]
    }

    /// An array of this image's shape.
    fn shaped<'py, T: numpy::Element + Copy>(
        &self,
        py: Python<'py>,
        values: &[T],
    ) -> PyResult<Bound<'py, PyAny>> {
        field::array(py, values, &[self.height(), self.width])
    }

    /// Names every field, so a new one fails to build until it is covered.
    #[expect(dead_code, reason = "only compiled, to check the fields are all named")]
    fn every_field(v: &batchplan::DepthImage<'_>) {
        let batchplan::DepthImage {
            depth: _,
            width: _,
            intrinsics: _,
            camera: _,
        } = v;
    }
}

#[pymethods]
impl DepthImage {
    /// The image of `depth`, `(height, width)` meters, seen by a camera of `intrinsics` at
    /// `camera`.
    #[new]
    fn new(depth: &Bound<'_, PyAny>, intrinsics: &Intrinsics, camera: &Pose) -> PyResult<Self> {
        let [_, width] = image_shape(depth, "a depth image")?;
        Ok(Self {
            depth: field::floats(depth)?,
            width,
            intrinsics: intrinsics.0,
            camera: camera.0,
        })
    }

    /// Meters along the camera's z axis, `(height, width)`.
    #[getter]
    fn depth<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.shaped(py, &self.depth)
    }

    /// Pixels per row.
    #[getter]
    fn width(&self) -> usize {
        self.width
    }

    /// The camera's pinhole model.
    #[getter]
    fn intrinsics(&self) -> Intrinsics {
        Intrinsics(self.intrinsics)
    }

    /// The camera's pose in the frame grids and maps are built in.
    #[getter]
    fn camera(&self) -> Pose {
        Pose(self.camera)
    }

    /// A copy with the fields given changed: `depth`, `intrinsics`, `camera`. A depth of another
    /// shape gives the image that shape.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut image = Self {
            depth: self.depth.clone(),
            width: self.width,
            intrinsics: self.intrinsics,
            camera: self.camera,
        };
        for (key, value) in changes.into_iter().flatten() {
            let key: String = key.extract()?;
            match key.as_str() {
                "depth" => {
                    image.width = image_shape(&value, "a depth image")?[1];
                    image.depth = field::floats(&value)?;
                }
                "intrinsics" => image.intrinsics = batchplan::Intrinsics::from_py(&value)?,
                "camera" => image.camera = batchplan::Pose::from_py(&value)?,
                _ => {
                    return Err(PyTypeError::new_err(format!(
                        "DepthImage has no field '{key}'"
                    )));
                }
            }
        }
        Ok(image)
    }

    /// The image's depths with the readings that lie between two surfaces left out (0, as are
    /// pixels without a reading), `(height, width)`: those of pixels that mix a near surface with
    /// what lies behind it, which a depth camera gives along every edge. Filter first, then mask,
    /// read points, surfaces, grids and maps from `image.replace(depth=filtered)`.
    /// `DepthFilter()` if not given.
    #[pyo3(signature = (filter = None))]
    fn filtered<'py>(
        &self,
        py: Python<'py>,
        filter: Option<&DepthFilter>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let filter = filter.map(|f| f.0).unwrap_or_default();
        let depths = py.detach(|| self.image().filtered(&filter)).or_raise()?;
        self.shaped(py, &depths)
    }

    /// Each pixel's reading as a point in the frame the camera is posed in, `(height, width, 3)`:
    /// `NaN` where the pixel has no reading or its reading is the robot's (`robot`, this image's
    /// mask).
    #[pyo3(signature = (robot = None))]
    fn points<'py>(
        &self,
        py: Python<'py>,
        robot: Option<&RobotMask>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mask = robot.map(|r| &r.mask);
        let points = py.detach(|| self.image().points(mask)).or_raise()?;
        let flat: Vec<f32> = (points.iter())
            .flat_map(|p| p.unwrap_or(Vec3::NAN).to_array())
            .collect();
        field::array(py, &flat, &[self.height(), self.width, 3])
    }

    /// Which of this image's readings are of `robot` at configuration `q`, or of what it holds
    /// (`holding`, a `Held` each, as a problem's `holding` takes one): those whose points lie
    /// inside its collision spheres grown by `padding` (meters), or within `padding` of a held
    /// object where its hand holds it. Pass it to `SdfGrid.from_depth`, `OccupancyMap.integrate`
    /// or `Surface.from_depth`: readings of the robot are then not obstacles, and the space it
    /// fills is free. Grids from depth images grow toward collision by about three voxels; pad
    /// by more.
    #[pyo3(signature = (robot, q, padding, holding = None))]
    fn robot_mask(
        &self,
        py: Python<'_>,
        robot: &Robot,
        q: &Bound<'_, PyAny>,
        padding: f32,
        holding: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<RobotMask> {
        let q = Vec::<f32>::from_py(q)?;
        let holding = holding.map(Vec::<batchplan::Held>::from_py).transpose()?;
        let holding = holding.unwrap_or_default();
        let mask = py
            .detach(|| self.image().robot_mask(&robot.0, &q, padding, &holding))
            .or_raise()?;
        Ok(RobotMask {
            mask,
            width: self.width,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "DepthImage({}x{}, camera={:?})",
            self.width,
            self.height(),
            self.camera
        )
    }
}

/// Which of one depth image's readings are a robot's (`DepthImage.robot_mask`), or of the shapes
/// a caller holds (`with_shapes`), or read just behind them (`with_band`).
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct RobotMask {
    mask: batchplan::RobotMask,
    width: usize,
}

impl RobotMask {
    /// The mask as the library takes it.
    pub(crate) fn mask(&self) -> &batchplan::RobotMask {
        &self.mask
    }
}

#[pymethods]
impl RobotMask {
    /// Per pixel, `(height, width)`: whether its reading is of the robot, of what it holds, or of
    /// a shape the mask was given. A caller may flag more, with `replace(on_robot=flags)`, as the
    /// readings of an object it is about to grasp: a flagged reading is left out of a grid or a
    /// map as the robot's is.
    #[getter]
    fn on_robot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let flags = &self.mask.on_robot;
        field::array(py, flags, &[flags.len() / self.width.max(1), self.width])
    }

    /// A copy with `on_robot` changed: flags of the same image, `(height, width)`.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut mask = self.mask.clone();
        for (key, value) in changes.into_iter().flatten() {
            let key: String = key.extract()?;
            if key != "on_robot" {
                return Err(PyTypeError::new_err(format!(
                    "RobotMask has no field '{key}' a caller sets"
                )));
            }
            let shape = [self.mask.on_robot.len() / self.width.max(1), self.width];
            mask.on_robot = image_flags(&value, shape, "on_robot")?;
        }
        Ok(Self {
            mask,
            width: self.width,
        })
    }

    /// The mask with `shapes` (obstacles, in the image's frame) left out as the robot is: a
    /// reading within `margin` of a shape is that shape's, and the space a shape fills is free in
    /// a grid or a map of the image. `margin` is `(c0, c1, c2)`: a reading at depth `z` may lie
    /// `c0 + c1 * z + c2 * z * z` meters from a shape and be its. `image` is the image the mask was
    /// made of; its rows are read on the device's threads.
    fn with_shapes(
        &self,
        py: Python<'_>,
        device: &Device,
        image: &DepthImage,
        shapes: &Bound<'_, PyAny>,
        margin: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let shapes = Vec::<batchplan::Obstacle>::from_py(shapes)?;
        let margin = <[f32; 3]>::from_py(margin)?;
        let mask = self.mask.clone();
        let image = image.image();
        let mask = py
            .detach(|| mask.with_shapes(&device.device, &image, &shapes, margin))
            .or_raise()?;
        Ok(Self {
            mask,
            width: self.width,
        })
    }

    /// The mask with the readings flagged that a camera gives just behind a flagged thing's
    /// outline, within `pixels` pixels of it and behind its surface by more than `margin` at
    /// their depth (as `with_shapes` takes it), on a ray that does not enter the thing. `pixels`
    /// is the camera's: 1 for a sensor that samples disparity a fraction of a pixel off, half the
    /// window for a stereo block matcher; 0 changes nothing.
    fn with_band(
        &self,
        py: Python<'_>,
        device: &Device,
        image: &DepthImage,
        margin: &Bound<'_, PyAny>,
        pixels: usize,
    ) -> PyResult<Self> {
        let margin = <[f32; 3]>::from_py(margin)?;
        let mask = self.mask.clone();
        let image = image.image();
        let mask = py
            .detach(|| mask.with_band(&device.device, &image, margin, pixels))
            .or_raise()?;
        Ok(Self {
            mask,
            width: self.width,
        })
    }

    fn __repr__(&self) -> String {
        let flagged = self.mask.on_robot.iter().filter(|&&f| f).count();
        format!(
            "RobotMask({flagged} of {} pixels flagged)",
            self.mask.on_robot.len()
        )
    }
}

/// Signed distances (meters, negative inside) on a regular grid in its own frame, stored as half
/// floats and interpolated trilinearly. Built grids err toward collision: each point holds at most
/// the true signed distance, lowered by half a voxel diagonal. `Obstacle.from_grid` puts one in a
/// world; worlds that share a grid object share its values on the device.
#[pyclass(module = "batchplan", frozen)]
#[derive(Clone)]
pub(crate) struct SdfGrid(pub(crate) Arc<batchplan::SdfGrid>);

#[pymethods]
impl SdfGrid {
    /// A grid holding `distances` at `dims = (nx, ny, nz)` points `voxel` apart from `origin`,
    /// x fastest: flat, or shaped `(nz, ny, nx)`, so `distances[z, y, x]` is the point at
    /// `origin + voxel * (x, y, z)` (an array indexed `[x, y, z]` is `a.transpose(2, 1, 0)`).
    /// Rounded to the nearest half float; no conservative offset is applied. Raises `InputError`
    /// for distances of any other shape.
    #[new]
    fn new(
        py: Python<'_>,
        dims: [u32; 3],
        voxel: f32,
        origin: &Bound<'_, PyAny>,
        distances: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let shape: Vec<usize> = py
            .import("numpy")?
            .call_method1("shape", (distances,))?
            .extract()?;
        let [nx, ny, nz] = dims.map(|d| d as usize);
        if shape.len() != 1 && shape != [nz, ny, nx] {
            return Err(InputError::new_err(format!(
                "distances need the shape (nz, ny, nx) = ({nz}, {ny}, {nx}), x fastest, or a \
                 flat one, got {shape:?}"
            )));
        }
        let distances = field::floats(distances)?;
        batchplan::SdfGrid::try_new(dims, voxel, Vec3::from_py(origin)?, &distances)
            .or_raise()
            .map(|grid| Self(Arc::new(grid)))
    }

    /// The distance field of a closed triangle mesh, in the mesh's frame: `vertices` `(n, 3)`,
    /// `triangles` `(m, 3)` indices into them. Open or non-manifold meshes have no inside and
    /// raise `InputError`. `SdfOptions()` if not given.
    #[staticmethod]
    #[pyo3(signature = (vertices, triangles, options = None))]
    fn from_mesh(
        py: Python<'_>,
        vertices: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        options: Option<&SdfOptions>,
    ) -> PyResult<Self> {
        let vertices = Vec::<Vec3>::from_py(vertices)?;
        let flat = indices(triangles)?;
        let shape: Vec<usize> = py
            .import("numpy")?
            .call_method1("shape", (triangles,))?
            .extract()?;
        if !matches!(shape.as_slice(), [_, 3] | [0]) {
            return Err(InputError::new_err(format!(
                "triangles need the shape (m, 3), got {shape:?}"
            )));
        }
        let triangles: Vec<[u32; 3]> = flat.as_chunks::<3>().0.to_vec();
        let options = options.map(|o| o.0).unwrap_or_default();
        py.detach(|| batchplan::SdfGrid::from_mesh(&vertices, &triangles, &options))
            .or_raise()
            .map(|grid| Self(Arc::new(grid)))
    }

    /// The distance field of the convex hull of `vertices` `(n, 3)`, as MuJoCo collides meshes.
    /// `SdfOptions()` if not given.
    #[staticmethod]
    #[pyo3(signature = (vertices, options = None))]
    fn from_convex_hull(
        py: Python<'_>,
        vertices: &Bound<'_, PyAny>,
        options: Option<&SdfOptions>,
    ) -> PyResult<Self> {
        let vertices = Vec::<Vec3>::from_py(vertices)?;
        let options = options.map(|o| o.0).unwrap_or_default();
        py.detach(|| batchplan::SdfGrid::from_convex_hull(&vertices, &options))
            .or_raise()
            .map(|grid| Self(Arc::new(grid)))
    }

    /// The distance field of surface points `(n, 3)`, such as a point cloud: voxels holding a
    /// point are solid. Built on `device`. `SdfOptions()` if not given.
    #[staticmethod]
    #[pyo3(signature = (device, points, options = None))]
    fn from_points(
        py: Python<'_>,
        device: &Device,
        points: &Bound<'_, PyAny>,
        options: Option<&SdfOptions>,
    ) -> PyResult<Self> {
        let points = Vec::<Vec3>::from_py(points)?;
        let options = options.map(|o| o.0).unwrap_or_default();
        py.detach(|| batchplan::SdfGrid::from_points(&device.device, &points, &options))
            .or_raise()
            .map(|grid| Self(Arc::new(grid)))
    }

    /// The distance field seen in one depth image, spanning the observed points plus the
    /// padding: space outside the image and along pixels without a reading is free, and space
    /// behind observed surfaces is what `behind` (an `Occlusion`) says. With a `RobotMask`
    /// (`robot`, or `None`), its readings are not obstacles and the space the robot fills is free.
    /// Built on `device`. `SdfOptions()` if not given.
    #[staticmethod]
    #[pyo3(signature = (device, image, robot, behind, options = None))]
    fn from_depth(
        py: Python<'_>,
        device: &Device,
        image: &DepthImage,
        robot: Option<&RobotMask>,
        behind: &Occlusion,
        options: Option<&SdfOptions>,
    ) -> PyResult<Self> {
        let options = options.map(|o| o.0).unwrap_or_default();
        let (image, mask, behind) = (image.image(), robot.map(|r| &r.mask), behind.rust());
        py.detach(|| batchplan::SdfGrid::from_depth(&device.device, &image, mask, behind, &options))
            .or_raise()
            .map(|grid| Self(Arc::new(grid)))
    }

    /// Grid points along x, y and z.
    #[getter]
    fn dims(&self) -> (u32, u32, u32) {
        let [x, y, z] = self.0.dims();
        (x, y, z)
    }

    /// Meters between neighbouring grid points.
    #[getter]
    fn voxel(&self) -> f64 {
        field::shortest(self.0.voxel())
    }

    /// The grid's first point, its box's lower corner, in its frame.
    #[getter]
    fn lower_corner<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.lower_corner().to_py(py)
    }

    /// The grid's last point, its box's upper corner, in its frame.
    #[getter]
    fn upper_corner<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.upper_corner().to_py(py)
    }

    /// The signed distance at point `p` (in the grid's frame), and its gradient.
    fn distance(&self, p: &Bound<'_, PyAny>) -> PyResult<Distance> {
        Ok(Distance(self.0.distance(Vec3::from_py(p)?)))
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.0 == other.0
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.0.dims();
        format!(
            "SdfGrid({x}x{y}x{z} points {} m apart from {})",
            self.0.voxel(),
            self.0.lower_corner()
        )
    }
}

/// How many of a map's voxels are occupied, free and never observed (`OccupancyMap.counts`).
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct MapCounts {
    /// Voxels more likely occupied than not.
    occupied: usize,
    /// Voxels observed and not more likely occupied than not.
    free: usize,
    /// Voxels no image has observed: outside every image, along pixels without a reading, or
    /// hidden behind a surface or the robot.
    unobserved: usize,
}

#[pymethods]
impl MapCounts {
    fn __repr__(&self) -> String {
        format!(
            "MapCounts(occupied={}, free={}, unobserved={})",
            self.occupied, self.free, self.unobserved
        )
    }
}

/// Views of a scene, an image and its mask or `None` each, held for a call.
struct Views<'py>(Vec<(Bound<'py, DepthImage>, Option<Bound<'py, RobotMask>>)>);

impl<'py> Views<'py> {
    fn from_py(views: &Bound<'py, PyAny>) -> PyResult<Self> {
        let views = field::items(views)?.into_iter().map(|view| {
            let (image, mask): (Bound<'py, DepthImage>, Option<Bound<'py, RobotMask>>) =
                view.extract()?;
            Ok((image, mask))
        });
        Ok(Self(views.collect::<PyResult<_>>()?))
    }

    /// The images, as the library takes them.
    fn images(&self) -> Vec<batchplan::DepthImage<'_>> {
        self.0
            .iter()
            .map(|(image, _)| image.get().image())
            .collect()
    }

    /// Each of `images` with its mask.
    fn with_masks<'a>(
        &'a self,
        images: &'a [batchplan::DepthImage<'a>],
    ) -> Vec<(
        &'a batchplan::DepthImage<'a>,
        Option<&'a batchplan::RobotMask>,
    )> {
        let masks = self
            .0
            .iter()
            .map(|(_, mask)| mask.as_ref().map(|m| &m.get().mask));
        images.iter().zip(masks).collect()
    }
}

/// `inside(middle, radius)` of a voxel as Python's `inside` says, or true for all without one;
/// the first error it raises is kept in `error` and stops the rest.
fn inside_of<'a, 'py>(
    py: Python<'py>,
    inside: Option<&'a Bound<'py, PyAny>>,
    error: &'a RefCell<Option<PyErr>>,
) -> impl Fn(Vec3, f32) -> bool {
    move |middle: Vec3, radius: f32| {
        let Some(inside) = inside else { return true };
        if error.borrow().is_some() {
            return false;
        }
        let asked = middle
            .to_py(py)
            .and_then(|m| inside.call1((m, field::shortest(radius))))
            .and_then(|answer| answer.is_truthy());
        asked.unwrap_or_else(|e| {
            *error.borrow_mut() = Some(e);
            false
        })
    }
}

/// Depth images fused over time, as OctoMap fuses them: a fixed grid in the world frame whose
/// voxels hold the log-odds that they are occupied. `grid` makes a distance grid of it. A map
/// changes in place (`integrate`, `free`, `clear`, `occupy`, `take_readings`, `take_surfaces`);
/// calls from several threads take turns.
#[pyclass(module = "batchplan", frozen)]
pub(crate) struct OccupancyMap(Mutex<Kept>);

/// A map, and how many calls have changed it: a take on a copy keeps the copy only where no
/// other call changed the map while Python's `inside` ran.
struct Kept {
    map: batchplan::OccupancyMap,
    changes: u64,
}

/// What a take from a map gives: the part it took, if any.
type Taken = PyResult<Option<batchplan::OccupancyMap>>;

/// The error a map whose call panicked raises from then on.
fn poisoned() -> PyErr {
    PyRuntimeError::new_err("a call on this map panicked, leaving it unusable")
}

impl OccupancyMap {
    fn of(map: batchplan::OccupancyMap) -> Self {
        Self(Mutex::new(Kept { map, changes: 0 }))
    }

    /// The map, once no other thread's call holds it, for a call that has let go of the
    /// interpreter.
    fn lock(&self) -> PyResult<MutexGuard<'_, Kept>> {
        self.0.lock().map_err(|_| poisoned())
    }

    /// The map, for a call that holds the interpreter: it waits for another thread's call with
    /// the interpreter let go, so that call's Python (a take's `inside`) runs meanwhile.
    fn lock_attached(&self, py: Python<'_>) -> PyResult<MutexGuard<'_, Kept>> {
        loop {
            match self.0.try_lock() {
                Ok(kept) => return Ok(kept),
                Err(TryLockError::Poisoned(_)) => return Err(poisoned()),
                Err(TryLockError::WouldBlock) => py.detach(|| drop(self.0.lock())),
            }
        }
    }

    /// What `take` takes from a copy of the map, with the map free meanwhile for every other
    /// call, those Python's `inside` makes among them, which read it as it was. The map becomes
    /// the copy only where `take` succeeds, and raises `RuntimeError` instead where another call
    /// changed it meanwhile.
    fn take_on_copy(
        &self,
        py: Python<'_>,
        take: impl FnOnce(&mut batchplan::OccupancyMap) -> Taken,
    ) -> PyResult<Option<Self>> {
        let (mut copy, changes) = {
            let kept = self.lock_attached(py)?;
            (kept.map.clone(), kept.changes)
        };
        let taken = take(&mut copy)?;
        let mut kept = self.lock_attached(py)?;
        if kept.changes != changes {
            return Err(PyRuntimeError::new_err(
                "the map changed while it was being taken from: take again",
            ));
        }
        (kept.map, kept.changes) = (copy, changes + 1);
        Ok(taken.map(Self::of))
    }
}

#[pymethods]
impl OccupancyMap {
    /// An unobserved map with `voxel` spacing whose points cover `lo` to `hi` (meters), weighing
    /// images as evidence (`Weighing.Evidence`).
    #[new]
    fn new(lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>, voxel: f32) -> PyResult<Self> {
        let map = batchplan::OccupancyMap::try_new(Vec3::from_py(lo)?, Vec3::from_py(hi)?, voxel)
            .or_raise()?;
        Ok(Self::of(map))
    }

    /// A map of one primitive obstacle (a distance grid raises `InputError`), laid out as
    /// `options` lays out a grid: solid in every voxel whose middle lies within half a voxel's
    /// diagonal of the shape, free elsewhere. `SdfOptions()` if not given.
    #[staticmethod]
    #[pyo3(signature = (shape, options = None))]
    fn from_shape(shape: &Obstacle, options: Option<&SdfOptions>) -> PyResult<Self> {
        let options = options.map(|o| o.0).unwrap_or_default();
        batchplan::OccupancyMap::from_shape(&shape.0, &options)
            .or_raise()
            .map(Self::of)
    }

    /// A copy that weighs the images it takes from then on as `weighing` says.
    fn with_weighing(&self, py: Python<'_>, weighing: &Weighing) -> PyResult<Self> {
        let weighing = match weighing {
            Weighing::Evidence => batchplan::Weighing::Evidence,
            Weighing::Latest => batchplan::Weighing::Latest,
        };
        let map = py.detach(|| Ok::<_, PyErr>(self.lock()?.map.clone()))?;
        Ok(Self::of(map.with_weighing(weighing)))
    }

    /// Fuses one depth image on `device`: voxels in front of a reading are misses, voxels at it
    /// and those holding a reading's point are hits, and the rest are not updated. With a
    /// `RobotMask`, pixels that see the robot only clear the space in front of it, and the space
    /// the robot fills is a miss wherever it is.
    #[pyo3(signature = (device, image, robot = None))]
    fn integrate(
        &self,
        py: Python<'_>,
        device: &Device,
        image: &DepthImage,
        robot: Option<&RobotMask>,
    ) -> PyResult<()> {
        let (image, mask) = (image.image(), robot.map(|r| &r.mask));
        py.detach(|| {
            let mut kept = self.lock()?;
            kept.changes += 1;
            kept.map.integrate(&device.device, &image, mask).or_raise()
        })
    }

    /// The probability that the voxel holding `p` is occupied; `None` if it was never observed
    /// or lies outside the map, or outside the region of a part of one.
    fn occupancy(&self, py: Python<'_>, p: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
        let p = Vec3::from_py(p)?;
        Ok(self
            .lock_attached(py)?
            .map
            .occupancy(p)
            .map(field::shortest))
    }

    /// How many voxels are occupied, free and never observed; of a part, those inside its region.
    fn counts(&self, py: Python<'_>) -> PyResult<MapCounts> {
        let counts = self.lock_attached(py)?.map.counts();
        Ok(MapCounts {
            occupied: counts.occupied,
            free: counts.free,
            unobserved: counts.unobserved,
        })
    }

    /// The middles of the voxels more likely occupied than not, `(n, 3)`, in the map's frame, x
    /// fastest.
    fn occupied<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let points = py.detach(|| Ok::<_, PyErr>(self.lock()?.map.occupied()))?;
        points.to_py(py)
    }

    /// The part of the map inside `region`, a shape in the map's frame: a map of its own that
    /// reaches `padding` past the region's bounds, every voxel that does not reach into the region
    /// left out. `map.part(object, padding).grid(device, Occlusion.Occupied())` is the object as
    /// the cameras saw into it. A part takes no images.
    fn part(&self, py: Python<'_>, region: &Obstacle, padding: f32) -> PyResult<Self> {
        py.detach(|| self.lock()?.map.part(&region.0, padding).or_raise())
            .map(Self::of)
    }

    /// Marks the voxels within `margin` of `shape` free, as where an object stood before the
    /// robot carried it away.
    fn free(&self, py: Python<'_>, shape: &Obstacle, margin: f32) -> PyResult<()> {
        py.detach(|| {
            let mut kept = self.lock()?;
            kept.changes += 1;
            kept.map.free(&shape.0, margin).or_raise()
        })
    }

    /// Marks the voxels within `margin` of `shape` never observed: what was seen there no longer
    /// holds, as where a drawer stood before it was pulled and where it stands now.
    fn clear(&self, py: Python<'_>, shape: &Obstacle, margin: f32) -> PyResult<()> {
        py.detach(|| {
            let mut kept = self.lock()?;
            kept.changes += 1;
            kept.map.clear(&shape.0, margin).or_raise()
        })
    }

    /// Marks the voxels within `margin` of `shape` occupied, with one hit's weight or the
    /// voxel's own where that is more: a shape the world held as an obstacle of its own goes back
    /// into the map.
    fn occupy(&self, py: Python<'_>, shape: &Obstacle, margin: f32) -> PyResult<()> {
        py.detach(|| {
            let mut kept = self.lock()?;
            kept.changes += 1;
            kept.map.occupy(&shape.0, margin).or_raise()
        })
    }

    /// The distance grid of the map, built on `device`: voxels more likely occupied than not are
    /// solid, and voxels never observed are solid or free as `unknown` (an `Occlusion`) says.
    /// Raises `InputError` if nothing is solid.
    fn grid(&self, py: Python<'_>, device: &Device, unknown: &Occlusion) -> PyResult<SdfGrid> {
        let unknown = unknown.rust();
        py.detach(|| self.lock()?.map.grid(&device.device, unknown).or_raise())
            .map(|grid| SdfGrid(Arc::new(grid)))
    }

    /// The map with each voxel cut into `divisions` per edge, `views` (pairs of a `DepthImage`
    /// and its `RobotMask` or `None`) fused again into the smaller voxels. Where the views show
    /// nothing, a smaller voxel keeps its parent's state.
    fn refined(
        &self,
        py: Python<'_>,
        device: &Device,
        views: &Bound<'_, PyAny>,
        divisions: u32,
    ) -> PyResult<Self> {
        let views = Views::from_py(views)?;
        let images = views.images();
        let views = views.with_masks(&images);
        py.detach(|| {
            let kept = self.lock()?;
            kept.map
                .refined(&device.device, &views, divisions)
                .or_raise()
        })
        .map(Self::of)
    }

    /// Takes out the occupied voxels that hold a point of `take` `(n, 3)` and none of `keep`, and
    /// pass `inside(middle, radius)`, the voxel's middle and the radius of the ball around it (all
    /// do without it), as a part padded by `padding`, leaving them free in the map; `None` where
    /// it took none.
    #[pyo3(signature = (take, keep, padding, inside = None))]
    fn take_readings<'py>(
        &self,
        py: Python<'py>,
        take: &Bound<'_, PyAny>,
        keep: &Bound<'_, PyAny>,
        padding: f32,
        inside: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Self>> {
        let (take, keep) = (Vec::<Vec3>::from_py(take)?, Vec::<Vec3>::from_py(keep)?);
        let error = RefCell::new(None);
        self.take_on_copy(py, |map| {
            let taken = map.take_readings(&take, &keep, padding, inside_of(py, inside, &error));
            match error.take() {
                Some(e) => Err(e),
                None => taken.or_raise(),
            }
        })
    }

    /// Takes out the voxels of the readings `selected` flags, per view a `bool` array of the
    /// view's image shape, `(height, width)`, for `views` (pairs of a `DepthImage` and its
    /// `RobotMask` or `None`) whose labels are known: a voxel is taken where a selected reading
    /// lands in it or its middle projects to a selected pixel within half a voxel of its depth,
    /// and stays where its box, as a camera sees it, meets a reading not selected. They must pass
    /// `inside(middle, radius)` too, where it is given. A part padded by `padding`, or `None`
    /// where it took none.
    #[pyo3(signature = (device, views, selected, padding, inside = None))]
    fn take_surfaces<'py>(
        &self,
        py: Python<'py>,
        device: &Device,
        views: &Bound<'_, PyAny>,
        selected: &Bound<'_, PyAny>,
        padding: f32,
        inside: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Option<Self>> {
        let views = Views::from_py(views)?;
        let images = views.images();
        let views = views.with_masks(&images);
        let selected = field::items(selected)?;
        if selected.len() != views.len() {
            return Err(InputError::new_err(format!(
                "{} selections for {} views: one a view",
                selected.len(),
                views.len()
            )));
        }
        let each = selected
            .iter()
            .zip(&views)
            .enumerate()
            .map(|(v, (flags, (image, _)))| {
                let shape = [image.depth.len() / image.width.max(1), image.width];
                image_flags(flags, shape, &format!("view {v}'s selection"))
            });
        let selected: Vec<Vec<bool>> = each.collect::<PyResult<_>>()?;
        let is_selected = |view: usize, pixel: usize| selected[view][pixel];
        let error = RefCell::new(None);
        self.take_on_copy(py, |map| {
            let inside = inside_of(py, inside, &error);
            let taken = map.take_surfaces(&device.device, &views, is_selected, padding, inside);
            match error.take() {
                Some(e) => Err(e),
                None => taken.or_raise(),
            }
        })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let counts = self.lock_attached(py)?.map.counts();
        Ok(format!(
            "OccupancyMap(occupied={}, free={}, unobserved={})",
            counts.occupied, counts.free, counts.unobserved
        ))
    }
}

/// Which shape each point lies on (`sdf.on_shapes`), per point: `shape`, the shape's index among
/// those given, -1 where the point lies on none; and `distance`, how far from that shape's
/// surface the point lies (meters, negative inside it), `NaN` where it lies on none.
#[pyclass(module = "batchplan", frozen, get_all)]
pub(crate) struct OnShape {
    /// Per point, the shape it lies on, or -1 (`int64`).
    shape: Py<PyAny>,
    /// Per point, its distance from that shape's surface, or `NaN` (`float32`).
    distance: Py<PyAny>,
}

#[pymethods]
impl OnShape {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("OnShape({} points)", self.shape.bind(py).len()?))
    }
}

/// Which of `shapes` each of `points` `(n, 3)` lies on: per point, the shape nearest it, as
/// `Obstacle.distance` measures, where the point is no farther from that shape's surface than its
/// `reach` (meters, one a point); of shapes as near, the first. None for a point farther than its
/// reach from every shape, for one whose reach is negative or no number, as a caller marks a point
/// it has none for, and for one with a coordinate that is no number. On the device's threads.
#[pyfunction]
pub(crate) fn on_shapes(
    py: Python<'_>,
    device: &Device,
    shapes: &Bound<'_, PyAny>,
    points: &Bound<'_, PyAny>,
    reach: &Bound<'_, PyAny>,
) -> PyResult<OnShape> {
    let shapes = Vec::<batchplan::Obstacle>::from_py(shapes)?;
    let points = Vec::<Vec3>::from_py(points)?;
    let reach = field::floats(reach)?;
    let on = py
        .detach(|| batchplan::sdf::on_shapes(&device.device, &shapes, &points, &reach))
        .or_raise()?;
    let shape: Vec<i64> = (on.iter())
        .map(|o| o.map_or(-1, |o| i64::try_from(o.shape).unwrap_or(i64::MAX)))
        .collect();
    let distance: Vec<f32> = on
        .iter()
        .map(|o| o.map_or(f32::NAN, |o| o.distance))
        .collect();
    Ok(OnShape {
        shape: field::array(py, &shape, &[shape.len()])?.unbind(),
        distance: field::array(py, &distance, &[distance.len()])?.unbind(),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Intrinsics>()?;
    m.add_class::<DepthFilter>()?;
    m.add_class::<Occlusion>()?;
    m.add_class::<Weighing>()?;
    m.add_class::<DepthImage>()?;
    m.add_class::<RobotMask>()?;
    m.add_class::<SdfGrid>()?;
    m.add_class::<MapCounts>()?;
    m.add_class::<OccupancyMap>()?;
    m.add_class::<OnShape>()?;
    let sdf = PyModule::new(m.py(), "sdf")?;
    sdf.add_function(wrap_pyfunction!(on_shapes, &sdf)?)?;
    m.add_submodule(&sdf)?;
    Ok(())
}
