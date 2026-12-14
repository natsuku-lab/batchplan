//! How values cross between Rust and Python, and the frozen classes that hold batchplan's value
//! types.
//!
//! A value class holds the Rust value itself, so passing it to a call costs a clone, not a
//! conversion. Its fields are read through getters that return immutable views (tuples, read-only
//! arrays), and changed by `replace(**changes)`, as Rust's struct update syntax does: a getter's
//! result can't be mutated in the belief that the value changes.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::time::Duration;

use batchplan::glam::{Mat3, Quat, Vec3};
use numpy::{AllowTypeChange, Element, PyArray1, PyArrayLike1, PyArrayMethods};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyIndexError, PyTypeError};
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PyString, PyTuple};

use crate::error::InputError;

/// Iterates over an owned snapshot, leaving the world free to change.
pub(crate) struct Iter<T>(pub(crate) Vec<T>);

impl<'py, T: IntoPyObject<'py>> IntoPyObject<'py> for Iter<T> {
    type Target = pyo3::types::PyIterator;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;
    const OUTPUT_TYPE: PyStaticExpr = pyo3::type_hint_subscript!(
        pyo3::type_hint_identifier!("collections.abc", "Iterator"),
        T::OUTPUT_TYPE
    );

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        self.0.into_pyobject(py)?.try_iter()
    }
}

/// Either return value, passed through with its own Python representation.
#[derive(IntoPyObject)]
pub(crate) enum Either<A, B> {
    Left(A),
    Right(B),
}

/// A parameter converted using the same rules as a value class's fields.
pub(crate) struct In<T>(pub(crate) T);

impl<'a, 'py, T: Field> FromPyObject<'a, 'py> for In<T> {
    type Error = PyErr;
    const INPUT_TYPE: PyStaticExpr = T::INPUT;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        T::from_py(&obj).map(Self)
    }
}

/// A typed argument converted after PyO3 checks the other parameters or the call checks their
/// shapes. A borrowed reference also avoids retaining a caller’s object. In particular,
/// a rejected call must not consume an iterator supplied for a later argument.
pub(crate) struct Deferred<'a, 'py, T>(
    Borrowed<'a, 'py, PyAny>,
    std::marker::PhantomData<fn() -> T>,
);

impl<'py, T: pyo3::conversion::FromPyObjectOwned<'py>> Deferred<'_, 'py, T> {
    pub(crate) fn read(self) -> PyResult<T> {
        self.0.extract().map_err(Into::into)
    }
}

impl<'a, 'py, T: pyo3::conversion::FromPyObjectOwned<'py>> FromPyObject<'a, 'py>
    for Deferred<'a, 'py, T>
{
    type Error = std::convert::Infallible;
    const INPUT_TYPE: PyStaticExpr = T::INPUT_TYPE;
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(obj, std::marker::PhantomData))
    }
}

/// Array-like input whose required shape depends on the robot or on another argument.
/// The call checks the shape before flattening, so dimensions and ragged input remain visible.
pub(crate) struct ArrayLike<'a, 'py>(pub(crate) Borrowed<'a, 'py, PyAny>);

impl<'a, 'py> FromPyObject<'a, 'py> for ArrayLike<'a, 'py> {
    type Error = std::convert::Infallible;
    const INPUT_TYPE: PyStaticExpr = ARRAY_LIKE;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(obj))
    }
}

/// One array-like supplied by an iterable. Its shape is checked against the other arguments.
pub(crate) struct ArrayInput<'py>(pub(crate) Bound<'py, PyAny>);

impl<'a, 'py> FromPyObject<'a, 'py> for ArrayInput<'py> {
    type Error = std::convert::Infallible;
    const INPUT_TYPE: PyStaticExpr = ARRAY_LIKE;
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(obj.to_owned()))
    }
}

/// An iterable of array-like objects whose shapes are checked together after iteration ends.
pub(crate) struct Arrays<'py>(pub(crate) Vec<Bound<'py, PyAny>>);

impl<'a, 'py> FromPyObject<'a, 'py> for Arrays<'py> {
    type Error = PyErr;
    const INPUT_TYPE: PyStaticExpr = pyo3::type_hint_subscript!(
        pyo3::type_hint_identifier!("collections.abc", "Iterable"),
        ARRAY_LIKE
    );
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        items(&obj).map(Self)
    }
}

/// Items of a non-string iterable, each extracted by PyO3.
pub(crate) struct Items<T, const STRINGS: bool = false>(pub(crate) Vec<T>);

impl<'a, 'py, T: pyo3::conversion::FromPyObjectOwned<'py>, const STRINGS: bool>
    FromPyObject<'a, 'py> for Items<T, STRINGS>
{
    type Error = PyErr;
    const INPUT_TYPE: PyStaticExpr = pyo3::type_hint_subscript!(
        pyo3::type_hint_identifier!("collections.abc", "Iterable"),
        T::INPUT_TYPE
    );

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if STRINGS {
            let each = obj
                .try_iter()?
                .map(|item| item?.extract().map_err(Into::into));
            return each.collect::<PyResult<_>>().map(Self);
        }
        let items = items(&obj)?;
        items
            .iter()
            .map(|item| item.extract().map_err(Into::into))
            .collect::<PyResult<_>>()
            .map(Self)
    }
}

/// A converted field. Keeping the Python object preserves identity for stored result fields.
pub(crate) struct Out<T>(Py<PyAny>, std::marker::PhantomData<T>);

impl<'py, T: Field> IntoPyObject<'py> for Out<T> {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;
    const OUTPUT_TYPE: PyStaticExpr = T::OUTPUT;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        Ok(self.0.into_bound(py))
    }
}

macro_rules! tuple_hint {
    ($item:expr) => {
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("builtins", "tuple"),
            $item,
            $crate::field::ELLIPSIS
        )
    };
}

pub(crate) use tuple_hint;

/// A Python tuple built from values of one type, without copying it when a property is read.
pub(crate) struct Tuple<T>(Py<PyTuple>, std::marker::PhantomData<fn() -> T>);

impl<T> Tuple<T> {
    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        Self(self.0.clone_ref(py), std::marker::PhantomData)
    }

    pub(crate) fn empty(py: Python<'_>) -> Self {
        Self(PyTuple::empty(py).unbind(), std::marker::PhantomData)
    }

    pub(crate) fn new<'py, I>(py: Python<'py>, items: I) -> PyResult<Self>
    where
        I: IntoIterator<Item = T>,
        I::IntoIter: ExactSizeIterator,
        T: IntoPyObject<'py>,
    {
        Ok(Self(
            PyTuple::new(py, items)?.unbind(),
            std::marker::PhantomData,
        ))
    }

    pub(crate) fn bind<'py>(&self, py: Python<'py>) -> &Bound<'py, PyTuple> {
        self.0.bind(py)
    }
}

impl<'py, T: IntoPyObject<'py>> IntoPyObject<'py> for Tuple<T> {
    type Target = PyTuple;
    type Output = Bound<'py, PyTuple>;
    type Error = std::convert::Infallible;
    const OUTPUT_TYPE: PyStaticExpr = tuple_hint!(T::OUTPUT_TYPE);

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(self.0.into_bound(py))
    }
}

impl<'a, 'py, T: IntoPyObject<'py>> IntoPyObject<'py> for &'a Tuple<T> {
    type Target = PyTuple;
    type Output = Borrowed<'a, 'py, PyTuple>;
    type Error = std::convert::Infallible;
    const OUTPUT_TYPE: PyStaticExpr = Tuple::<T>::OUTPUT_TYPE;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(self.0.bind_borrowed(py))
    }
}

impl<'a, 'py, T: IntoPyObject<'py>> FromPyObject<'a, 'py> for Tuple<T>
where
    Self: Mirror,
{
    type Error = PyErr;
    const INPUT_TYPE: PyStaticExpr = Tuple::<T>::OUTPUT_TYPE;

    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let tuple = Self(obj.extract()?, std::marker::PhantomData);
        tuple.native(obj.py())?;
        Ok(tuple)
    }
}

/// A Rust value as Python sees it, both ways.
pub(crate) trait Field: Sized {
    const INPUT: PyStaticExpr;
    const OUTPUT: PyStaticExpr;

    fn out(&self, py: Python<'_>) -> PyResult<Out<Self>> {
        Ok(Out::stored(self.to_py(py)?))
    }

    /// The value as a Python object.
    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>>;
    /// The value from a Python object.
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self>;
}

/// The two hints of a custom conversion, also used by the stub generator.
macro_rules! hints {
    ($input:expr, $output:expr) => {
        const INPUT: pyo3::inspect::PyStaticExpr = $input;
        const OUTPUT: pyo3::inspect::PyStaticExpr = $output;
    };
    (class $class:ty) => {
        $crate::field::hints!(
            <$class as pyo3::PyTypeInfo>::TYPE_HINT,
            <$class as pyo3::PyTypeInfo>::TYPE_HINT
        );
    };
}

pub(crate) use hints;

pub(crate) const ARRAY_LIKE: PyStaticExpr =
    pyo3::type_hint_identifier!("numpy.typing", "ArrayLike");
pub(crate) const FLOAT_ARRAY: PyStaticExpr = pyo3::type_hint_subscript!(
    pyo3::type_hint_identifier!("numpy.typing", "NDArray"),
    pyo3::type_hint_identifier!("numpy", "float32")
);
pub(crate) const BOOL_ARRAY: PyStaticExpr = pyo3::type_hint_subscript!(
    pyo3::type_hint_identifier!("numpy.typing", "NDArray"),
    pyo3::type_hint_identifier!("numpy", "bool_")
);
pub(crate) const ELLIPSIS: PyStaticExpr = PyStaticExpr::Constant {
    value: pyo3::inspect::PyStaticConstant::Ellipsis,
};

macro_rules! union_hint {
    ($($item:expr),+) => {{
        use pyo3::type_hint_union;
        type_hint_union!($($item),+)
    }};
}

pub(crate) use union_hint;

macro_rules! plain_field {
    ($($ty:ty),*) => {$(
        impl Field for $ty {
            hints!(<$ty>::INPUT_TYPE, <$ty>::OUTPUT_TYPE);

            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                self.clone().into_bound_py_any(py)
            }
            fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                value.extract()
            }
        }
    )*};
}

plain_field!(bool, u32, u64, usize, String, PathBuf);

/// Hands, worlds and obstacles are plain `int`s in Python, their indices.
macro_rules! index_field {
    ($($ty:ident),*) => {$(
        impl Field for batchplan::$ty {
            hints!(usize::INPUT_TYPE, usize::OUTPUT_TYPE);

            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                self.0.into_bound_py_any(py)
            }
            fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                value.extract().map(batchplan::$ty)
            }
        }
    )*};
}

index_field!(Hand, WorldId, ObstacleId);

/// Python floats are f64: an f32 goes out as the shortest decimal that reads back as it, so
/// `IkOptions().position_tolerance == 0.001` holds. Every f32 the package returns goes through
/// here.
pub(crate) fn shortest(x: f32) -> f64 {
    x.to_string()
        .parse()
        .expect("an f32's decimal form, `inf` and `NaN` included, parses as an f64")
}

/// Item `index` of `len`, counted from the end where negative, as a Python sequence counts: an
/// `IndexError` naming `what` past either end.
pub(crate) fn index(index: isize, len: usize, what: &str) -> PyResult<usize> {
    let from_end = index.checked_add_unsigned(len).filter(|_| index < 0);
    usize::try_from(from_end.unwrap_or(index))
        .ok()
        .filter(|&i| i < len)
        .ok_or_else(|| PyIndexError::new_err(format!("{what} {index} of {len}")))
}

/// The f32 nearest `x`: what a float from Python, or one `shortest` gave it, means to batchplan.
#[expect(
    clippy::cast_possible_truncation,
    reason = "batchplan computes in f32; the nearest f32 is the value meant"
)]
pub(crate) fn narrow(x: f64) -> f32 {
    x as f32
}

impl Field for f32 {
    hints!(f32::INPUT_TYPE, f32::OUTPUT_TYPE);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        shortest(*self).into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(narrow(value.extract()?))
    }
}

/// Seconds.
impl Field for Duration {
    hints!(f32::INPUT_TYPE, f32::OUTPUT_TYPE);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.as_secs_f64().into_bound_py_any(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let seconds: f64 = value.extract()?;
        Duration::try_from_secs_f64(seconds).map_err(|_| {
            InputError::new_err(format!(
                "need finite seconds ≥ 0 that fit a duration, got {seconds}"
            ))
        })
    }
}

impl<T: Field> Field for Option<T> {
    hints!(
        crate::field::union_hint!(
            T::INPUT,
            <pyo3::types::PyNone as pyo3::PyTypeInfo>::TYPE_HINT
        ),
        crate::field::union_hint!(
            T::OUTPUT,
            <pyo3::types::PyNone as pyo3::PyTypeInfo>::TYPE_HINT
        )
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Some(v) => v.to_py(py),
            None => Ok(py.None().into_bound(py)),
        }
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if value.is_none() {
            Ok(None)
        } else {
            T::from_py(value).map(Some)
        }
    }
}

/// Maps go out as read-only views (`types.MappingProxyType`), so they can't be changed in place,
/// and come in from any mapping.
macro_rules! map_field {
    ($($map:ident),*) => {$(
        impl<T: Field> Field for $map<String, T> {
            hints!(pyo3::type_hint_subscript!(
                pyo3::type_hint_identifier!("collections.abc", "Mapping"),
                String::OUTPUT_TYPE, T::INPUT),
                   pyo3::type_hint_subscript!(
                pyo3::type_hint_identifier!("types", "MappingProxyType"),
                String::OUTPUT_TYPE, T::OUTPUT));

            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                let dict = PyDict::new(py);
                for (key, value) in self {
                    dict.set_item(key, value.to_py(py)?)?;
                }
                py.import("types")?.getattr("MappingProxyType")?.call1((dict,))
            }
            fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                let items = value.cast::<PyMapping>()?.items()?;
                let entries = items.iter().map(|item| {
                    let (k, v): (String, Bound<'_, PyAny>) = item.extract()?;
                    Ok((k, T::from_py(&v)?))
                });
                entries.collect()
            }
        }
    )*};
}

map_field!(HashMap, BTreeMap);

/// Two values from any two-item iterable but a string, out as a tuple.
impl<A: Field, B: Field> Field for (A, B) {
    hints!(
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("collections.abc", "Iterable"),
            crate::field::union_hint!(A::INPUT, B::INPUT)
        ),
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("builtins", "tuple"),
            A::OUTPUT,
            B::OUTPUT
        )
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(PyTuple::new(py, [self.0.to_py(py)?, self.1.to_py(py)?])?.into_any())
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let items = items(value)?;
        let [a, b] = <[_; 2]>::try_from(items).map_err(|items: Vec<_>| {
            InputError::new_err(format!("need a pair, got {} items", items.len()))
        })?;
        Ok((A::from_py(&a)?, B::from_py(&b)?))
    }
}

/// The items of any iterable but a string, which would be taken letter by letter.
pub(crate) fn items<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if value.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("need a sequence, got a string"));
    }
    value.try_iter()?.collect()
}

/// Sequences go out as tuples, so they can't be appended to in place, and come in from any
/// iterable but a string.
macro_rules! tuple_field {
    ($($ty:ty),*) => {$(
        impl $crate::field::Field for Vec<$ty> {
             $crate::field::hints!(pyo3::type_hint_subscript!(
                pyo3::type_hint_identifier!("collections.abc", "Iterable"),
                <$ty as $crate::field::Field>::INPUT),
                $crate::field::tuple_hint!(<$ty as $crate::field::Field>::OUTPUT));

            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                let items: Vec<Bound<'py, PyAny>> =
                    self.iter().map(|v| v.to_py(py)).collect::<PyResult<_>>()?;
                Ok(pyo3::types::PyTuple::new(py, items)?.into_any())
            }
            fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                let items = $crate::field::items(value)?;
                items.iter().map(<$ty as $crate::field::Field>::from_py).collect()
            }
        }
    )*};
}

pub(crate) use tuple_field;

tuple_field!(
    Option<batchplan::StartMotion>,
    Option<batchplan::Held>,
    u32,
    usize,
    String,
    PathBuf,
    HashMap<String, f32>,
    batchplan::WorldId,
    batchplan::ObstacleId
);

/// A read-only array of `values` (`float32`, `bool`), shaped `shape`.
pub(crate) fn ndarray<'py, T: Element + Copy>(
    py: Python<'py>,
    values: &[T],
    shape: &[usize],
) -> PyResult<Bound<'py, numpy::PyArrayDyn<T>>> {
    let flat = PyArray1::from_slice(py, values);
    read_only(flat.reshape(shape)?)
}

/// `array`, made read-only: copies of a value's data that can't be changed in the belief that
/// the value changes.
pub(crate) fn read_only<T>(array: Bound<'_, T>) -> PyResult<Bound<'_, T>> {
    let flags = PyDict::new(array.py());
    flags.set_item("write", false)?;
    array.as_any().call_method("setflags", (), Some(&flags))?;
    Ok(array)
}

/// Array-like values flattened in C order and converted to the requested dtype.
pub(crate) fn flat<'py, T: Element + Copy + 'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<T>>
where
    for<'a> Vec<T>: FromPyObject<'a, 'py>,
{
    let np = value.py().import("numpy")?;
    let flat = np.call_method1("ravel", (value,))?;
    let array: PyArrayLike1<'_, T, AllowTypeChange> = flat.extract()?;
    Ok(array.as_array().iter().copied().collect())
}

/// Floats from any array-like, with exactly `n` of them: an `InputError` naming `what` if not.
pub(crate) fn floats_of(value: &Bound<'_, PyAny>, n: usize, what: &str) -> PyResult<Vec<f32>> {
    let v = flat::<f32>(value)?;
    if v.len() == n {
        Ok(v)
    } else {
        Err(InputError::new_err(format!(
            "{what} needs {n} numbers, got {}",
            v.len()
        )))
    }
}

/// Rows of `width` floats each from any array-like shaped `(rows, width)`, flattened in C order:
/// an `InputError` naming `what` for any other shape, so a batch given the wrong way round is
/// refused rather than read across its rows.
pub(crate) fn rows(value: &Bound<'_, PyAny>, width: usize, what: &str) -> PyResult<Vec<f32>> {
    // Rows of unequal lengths have no shape.
    let ragged = |_| InputError::new_err(format!("{what} needs the shape (rows, {width})"));
    let numpy = value.py().import("numpy")?;
    let shape = numpy.call_method1("shape", (value,)).map_err(ragged)?;
    let shape: Vec<usize> = shape.extract()?;
    // `[]` reads as shape (0,): no rows.
    if !matches!(shape.as_slice(), [_, w] if *w == width) && shape != [0] {
        return Err(InputError::new_err(format!(
            "{what} needs the shape (rows, {width}), got {shape:?}"
        )));
    }
    flat::<f32>(value)
}

/// A configuration or other vector: a 1-D array.
impl Field for Vec<f32> {
    hints!(ARRAY_LIKE, FLOAT_ARRAY);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        ndarray(py, self, &[self.len()]).map(Bound::into_any)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        flat::<f32>(value)
    }
}

/// `(x, y, z)`.
impl Field for Vec3 {
    hints!(ARRAY_LIKE, FLOAT_ARRAY);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        ndarray(py, &self.to_array(), &[3]).map(Bound::into_any)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Vec3::from_slice(&floats_of(value, 3, "a point")?))
    }
}

/// A unit quaternion, scalar last: `(x, y, z, w)`, as ROS, SciPy and glam order it.
impl Field for Quat {
    hints!(ARRAY_LIKE, FLOAT_ARRAY);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        ndarray(py, &self.to_array(), &[4]).map(Bound::into_any)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let q = floats_of(value, 4, "a quaternion (x, y, z, w)")?;
        Ok(Quat::from_slice(&q))
    }
}

/// Spheres, `(n, 4)`: `x, y, z, radius`, from any array-like of that shape.
impl Field for Vec<[f32; 4]> {
    hints!(ARRAY_LIKE, FLOAT_ARRAY);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        ndarray(py, self.as_flattened(), &[self.len(), 4]).map(Bound::into_any)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let shape: Vec<usize> = value
            .py()
            .import("numpy")?
            .call_method1("shape", (value,))?
            .extract()?;
        // `[]` reads as shape (0,): no spheres.
        if !matches!(shape.as_slice(), [_, 4] | [0]) {
            return Err(InputError::new_err(format!(
                "spheres need the shape (n, 4), as x, y, z, radius each; got {shape:?}"
            )));
        }
        Ok(flat::<f32>(value)?.as_chunks::<4>().0.to_vec())
    }
}

/// A 3x3 matrix, `(3, 3)` row by row.
impl Field for Mat3 {
    hints!(ARRAY_LIKE, FLOAT_ARRAY);

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        ndarray(py, &self.transpose().to_cols_array(), &[3, 3]).map(Bound::into_any)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let rows = floats_of(value, 9, "a 3x3 matrix")?;
        Ok(Mat3::from_cols_slice(&rows).transpose())
    }
}

/// `(lower, upper)`.
impl Field for [f32; 2] {
    hints!(
        pyo3::type_hint_subscript!(
            pyo3::type_hint_identifier!("collections.abc", "Iterable"),
            f32::INPUT_TYPE
        ),
        <(f32, f32) as Field>::OUTPUT
    );

    fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        (self[0], self[1]).to_py(py)
    }
    fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (lower, upper) = <(f32, f32)>::from_py(value)?;
        Ok([lower, upper])
    }
}

/// Declares a frozen Python class around a batchplan value type: a getter per field (its doc the
/// property's), `replace(**changes)`, a `repr` in constructor form, and the [`Field`] conversion
/// that lets other classes hold it, which with `or Other` also takes what `Other` takes and
/// turns it into the value (`From`). Every field of the Rust struct is named, as a getter or under
/// `hidden`, so a field added to it fails to build here until the class covers it. A field whose
/// name Python reserves takes another with `as`: `from as "from_": f32`. A class of a submodule
/// names it with `in`:
/// `ExportOptions(batchplan_data::npy::ExportOptions) in "batchplan.npy" { .. }`.
macro_rules! value_class {
    (
        $(#[$meta:meta])*
        $name:ident($($inner:ident)::+) in $module:literal $($rest:tt)*
    ) => {
        $crate::field::value_class! {
            @class $module; $(#[$meta])* $name($($inner)::+) $($rest)*
        }
    };
    (
        $(#[$meta:meta])*
        $name:ident($($inner:ident)::+) $($rest:tt)*
    ) => {
        $crate::field::value_class! {
            @class "batchplan"; $(#[$meta])* $name($($inner)::+) $($rest)*
        }
    };
    (
        @class $module:literal;
        $(#[$meta:meta])*
        $name:ident($($inner:ident)::+) $(or $($other:ident)::+)? {
            $( $(#[$fmeta:meta])* $field:ident $(as $py:literal)?: $ty:ty ),* $(,)?
        }
        $( hidden { $( $hidden:ident ),* $(,)? } )?
        $( methods { $($methods:tt)* } )?
    ) => {
        $(#[$meta])*
        #[pyclass(module = $module, frozen)]
        #[derive(Clone)]
        pub(crate) struct $name(pub(crate) $($inner)::+);

        impl $name {
            /// `inner` with `changes` (field name to value) applied.
            fn changed(
                mut inner: $($inner)::+,
                changes: Option<&Bound<'_, pyo3::types::PyDict>>,
            ) -> PyResult<$($inner)::+> {
                for (key, value) in changes.into_iter().flatten() {
                    Self::set_field(&mut inner, &key.extract::<String>()?, &value)?;
                }
                Ok(inner)
            }

            fn set_field(
                inner: &mut $($inner)::+,
                key: &str,
                value: &Bound<'_, pyo3::types::PyAny>,
            ) -> PyResult<()> {
                match key {
                    $( $crate::field::py_name!($field $(, $py)?) => {
                        inner.$field = <$ty as $crate::field::Field>::from_py(value)?;
                    } )*
                    _ => {
                        let _ = value;
                        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                            "{} has no field '{key}'", stringify!($name)
                        )));
                    }
                }
                Ok(())
            }

            /// Names every field, so a new one fails to build until it is covered.
            #[expect(dead_code, reason = "only compiled, to check the fields are all named")]
            fn every_field(v: &$($inner)::+) {
                let $($inner)::+ { $( $field: _, )* $( $( $hidden: _, )* )? } = v;
            }
        }

        #[pymethods]
        impl $name {
            $(
                $(#[$fmeta])*
                #[getter]
                $( #[pyo3(name = $py)] )?
                fn $field(&self, py: Python<'_>) -> PyResult<$crate::field::Out<$ty>> {
                    $crate::field::Field::out(&self.0.$field, py)
                }
            )*

            /// A copy with the fields given changed.
            #[pyo3(signature = (**changes))]
            fn replace(&self, changes: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<Self> {
                Ok(Self(Self::changed(self.0.clone(), changes)?))
            }

            fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
                let fields: Vec<String> = vec![$(
                    format!(
                        "{}={}",
                        $crate::field::py_name!($field $(, $py)?),
                        $crate::field::Field::to_py(&self.0.$field, py)?.repr()?
                    ),
                )*];
                Ok(format!("{}({})", stringify!($name), fields.join(", ")))
            }

            $( $($methods)* )?
        }

        $crate::field::wrapper_field!($name($($inner)::+) $(or $($other)::+)?);
    };
}

pub(crate) use value_class;

/// The keywords a custom constructor or replace accepts. Convert in dictionary order so the
/// first rejected value and its error agree with applying the changes one at a time.
macro_rules! change_fields {
    ($class:ident($changes:ident, $value:ident) {
        $($name:ident: $ty:ty $(; $py:ident)? => $set:expr),* $(,)?
    } $suffix:literal) => {
        for (key, raw) in $changes.into_iter().flatten() {
            let key: String = key.extract()?;
            match key.as_str() {
                $(stringify!($name) => {
                    $(let $py = raw.py();)?
                    let $value: $ty = raw.extract()?;
                    $set
                },)*
                _ => return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    concat!(stringify!($class), " has no field '{}'", $suffix), key
                ))),
            }
        }
    };
}

pub(crate) use change_fields;

/// Convert a frozen tuple class that owns a native value, optionally accepting another class.
macro_rules! wrapper_field {
    ($name:ident($inner:ty) $(or $other:ty)?) => {
        impl $crate::field::Field for $inner {
             $crate::field::hints!(crate::field::union_hint!(
                <$name as pyo3::PyTypeInfo>::TYPE_HINT
                    $(, <$other as $crate::field::Field>::INPUT)?),
                <$name as pyo3::PyTypeInfo>::TYPE_HINT);

            fn to_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
                Ok(Bound::new(py, $name(self.to_owned()))?.into_any())
            }
            fn from_py(value: &Bound<'_, PyAny>) -> PyResult<Self> {
                let not = match value.cast::<$name>() {
                    Ok(value) => return Ok(value.get().0.to_owned()),
                    Err(not) => not,
                };
                $(
                    if let Ok(other) = <$other as $crate::field::Field>::from_py(value) {
                        return Ok(other.into());
                    }
                )?
                Err(not.into())
            }
        }
    };
}

pub(crate) use wrapper_field;

/// A field's name in Python: its own, or the one `value_class!` gives it with `as`.
macro_rules! py_name {
    ($field:ident) => {
        stringify!($field)
    };
    ($field:ident, $py:literal) => {
        $py
    };
}

pub(crate) use py_name;

/// Field conversions whose Python types differ from the ordinary scalar and container rules.
/// Read the very same constants PyO3 embeds in its inspection metadata.
#[pyfunction]
pub(crate) fn _field_hints() -> BTreeMap<&'static str, (String, String)> {
    macro_rules! hints_for {
        ($($ty:ty),* $(,)?) => {
            BTreeMap::from([$((stringify!($ty), (
                <In<$ty>>::INPUT_TYPE.to_string(), <Out<$ty>>::OUTPUT_TYPE.to_string(),
            ))),*])
        };
    }
    use serde_json::{Map, Value};
    let mut hints = hints_for!(
        bool, u32, u64, usize, String, PathBuf, f32, Duration, Vec<f32>, Vec3, Quat,
        Vec<[f32; 4]>, Mat3, [f32; 2], batchplan::Hand, batchplan::ObstacleId, batchplan::WorldId,
        batchplan::Stroke, batchplan::PlanFailure, batchplan::Contact, batchplan::Goal,
        batchplan::JointTrajectory, batchplan::Keeps,
        batchplan::RobotPart, batchplan::WorldPart, batchplan::World, batchplan::ToolPathStop,
        batchplan_data::datagen::Origin, Map<String, Value>, Vec<Option<batchplan::Pose>>,
        Vec<Vec3>, Vec<bool>, [f32; 3],
    );
    for (name, input) in [
        ("HandSpeeds", crate::timing::HandSpeeds::INPUT_TYPE),
        (
            "Held.from_mujoco_body.also",
            Items::<crate::held::OtherGrip>::INPUT_TYPE,
        ),
        ("Views", crate::sdf::Views::INPUT_TYPE),
    ] {
        hints.insert(name, (input.to_string(), String::new()));
    }
    hints.insert(
        "Effect",
        (String::new(), crate::task::Effect::OUTPUT_TYPE.to_string()),
    );
    hints
}

/// A variant field kept in Python's representation, with its corresponding Rust value.
pub(crate) trait Mirror: Sized {
    type Native;
    fn from_native(py: Python<'_>, value: &Self::Native) -> PyResult<Self>;
    fn native(&self, py: Python<'_>) -> PyResult<Self::Native>;
    fn repr(&self, py: Python<'_>) -> PyResult<String>;
}

impl<T: Field> Mirror for Out<T> {
    type Native = T;
    fn from_native(py: Python<'_>, value: &T) -> PyResult<Self> {
        Ok(Self::stored(value.to_py(py)?))
    }
    fn native(&self, py: Python<'_>) -> PyResult<T> {
        T::from_py(self.0.bind(py))
    }
    fn repr(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.0.bind(py).repr()?.to_string())
    }
}

impl<T: Mirror> Mirror for Option<T> {
    type Native = Option<T::Native>;
    fn from_native(py: Python<'_>, value: &Self::Native) -> PyResult<Self> {
        value.as_ref().map(|v| T::from_native(py, v)).transpose()
    }
    fn native(&self, py: Python<'_>) -> PyResult<Self::Native> {
        self.as_ref().map(|v| v.native(py)).transpose()
    }
    fn repr(&self, py: Python<'_>) -> PyResult<String> {
        self.as_ref()
            .map_or_else(|| Ok("None".to_owned()), |v| v.repr(py))
    }
}

impl Mirror for f64 {
    type Native = f32;
    fn from_native(_: Python<'_>, value: &f32) -> PyResult<Self> {
        Ok(shortest(*value))
    }
    fn native(&self, _: Python<'_>) -> PyResult<f32> {
        Ok(narrow(*self))
    }
    fn repr(&self, _: Python<'_>) -> PyResult<String> {
        Ok(self.to_string())
    }
}

macro_rules! scalar_mirror {
    ($($ty:ty),*) => {$(
        impl Mirror for $ty {
            type Native = Self;
            fn from_native(_: Python<'_>, value: &Self) -> PyResult<Self> {
                Ok(value.to_owned())
            }
            fn native(&self, _: Python<'_>) -> PyResult<Self> { Ok(self.to_owned()) }
            fn repr(&self, py: Python<'_>) -> PyResult<String> {
                Ok(self.into_pyobject(py)?.repr()?.to_string())
            }
        }
    )*}
}

scalar_mirror!(bool, usize, String);

impl<T: Field> Out<T> {
    pub(crate) fn clone_ref(&self, py: Python<'_>) -> Self {
        Self(self.0.clone_ref(py), std::marker::PhantomData)
    }

    pub(crate) fn stored(value: Bound<'_, PyAny>) -> Self {
        Self(value.unbind(), std::marker::PhantomData)
    }

    pub(crate) fn bind<'py>(&self, py: Python<'py>) -> &Bound<'py, PyAny> {
        self.0.bind(py)
    }
}

impl<'a, 'py, T: Field> IntoPyObject<'py> for &'a Out<T> {
    type Target = PyAny;
    type Output = Borrowed<'a, 'py, PyAny>;
    type Error = std::convert::Infallible;
    const OUTPUT_TYPE: PyStaticExpr = T::OUTPUT;
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        Ok(self.0.bind_borrowed(py))
    }
}

// A caller-built variant exposes the same canonical field as a library-built one.
impl<'a, 'py, T: Field> FromPyObject<'a, 'py> for Out<T> {
    type Error = PyErr;
    const INPUT_TYPE: PyStaticExpr = T::INPUT;
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        T::from_py(&obj)?.out(obj.py())
    }
}

/// A data-carrying enum with the native variant and field names. Empty Python tuple variants
/// mirror Rust unit variants. A custom repr can omit large fields from the printed summary.
macro_rules! mirror_enum {
    (
        $(# $meta:tt)* pub(crate) enum $name:ident {
            $($(#[$vm:meta])* $variant:ident $fields:tt $(=> $shape:tt)?),* $(,)?
        }
        mirrors $inner:path;
        $(unknown $other:ident($doc:literal);)?
        $(from($input:ident);)?
        $(to($output:ident);)?
        $( $(#[$display_doc:meta])* display($strpy:ident);)?
        $(representation($reprpy:ident);)?
        $(repr($this:ident, $py:ident) $body:block)?
        $(methods { $($method:item)* })?
    ) => {
        $crate::field::mirror_enum!(@emit [$(# $meta)*] $name $inner,
            [$($(#[$vm])* $variant $fields,)* $(#[doc = $doc] $other { description: String },)?]
            {$($variant $fields $(=> $shape)?),*} [$( $other )?]
            $(from($input);)? $(to($output);)? $( $(#[$display_doc])* display($strpy);)?
            $(representation($reprpy);)?
            $(repr($this, $py) $body)? $(methods { $($method)* })?);
    };
    (@emit [$($attr:tt)*] $name:ident $inner:path, [$($decl:tt)*] $variants:tt $unknown:tt
        $(from($input:ident);)? $(to($output:ident);)?
        $( $(#[$display_doc:meta])* display($strpy:ident);)?
        $(representation($reprpy:ident);)? $(repr($this:ident, $py:ident) $body:block)?
        $(methods { $($method:item)* })?) => {
        $crate::field::mirror_enum!(@declare [$($attr)*] $name {$($decl)*});
        impl $name {
            $(pub(crate) fn new($input: Python<'_>, value: &$inner) -> PyResult<Self> {
                use $inner as Native;
                $crate::field::mirror_enum!(@from $input value $variants $unknown)
            })?
            $(pub(crate) fn native(&self, $output: Python<'_>) -> PyResult<$inner> {
                use $inner as Native;
                $crate::field::mirror_enum!(@to self $output $variants)
            })?
        }
        #[pymethods]
        impl $name {
            $($($method)*)?
            $( $(#[$display_doc])* fn __str__(&self, $strpy: Python<'_>) -> PyResult<String> {
                Ok(self.native($strpy)?.to_string())
            })?
            $(fn __repr__(&self, $reprpy: Python<'_>) -> PyResult<String> {
                $crate::field::mirror_enum!(@repr self $reprpy $name $variants)
            })?
            $(fn __repr__(&self, $py: Python<'_>) -> PyResult<String> {
                let $this = self;
                $body
            })?
        }
    };
    // PyO3 generates its equality match arms at the span of `eq`. Emit that token together
    // with the attribute so its arms and their local bindings share the same macro hygiene.
    (@declare [$(#[doc = $doc:expr])* #[pyclass(module = $module:literal, frozen, eq, hash)]
        #[derive($($trait:path),*)]] $name:ident $fields:tt) => {
        $(#[doc = $doc])* #[pyclass(module = $module, frozen, eq, hash)]
        #[derive($($trait),*)] pub(crate) enum $name $fields
    };
    (@declare [$($attr:tt)*] $name:ident $fields:tt) => {
        $($attr)* pub(crate) enum $name $fields
    };
    (@from $py:ident $val:ident {$($v:ident $f:tt $(=> $shape:tt)?),*} [$($other:ident)?]) => {
        Ok(match $val {
            $($crate::field::mirror_enum!(@pattern Native::$v $f $(=> $shape)?) =>
                $crate::field::mirror_enum!(@new Self::$v $f $py),)*
            $(other => Self::$other { description: format!("{other:?}") },)?
        })
    };
    (@to $val:ident $py:ident {$($v:ident $f:tt $(=> $shape:tt)?),*}) => {
        Ok(match $val {
            $($crate::field::mirror_enum!(@bind Self::$v $f) =>
                $crate::field::mirror_enum!(@native Native::$v $f $py $(=> $shape)?)),*
        })
    };
    (@repr $s:ident $py:ident $name:ident {$($v:ident $fields:tt $(=> $shape:tt)?),*}) => {
        Ok(match $s {
            $($crate::field::mirror_enum!(@bind Self::$v $fields) =>
                $crate::field::mirror_enum!(@text $name $v $fields $py)),*
        })
    };
    (@pattern $e:ident::$v:ident $fields:tt => $shape:tt) => { $e::$v $shape };
    (@native $e:ident::$v:ident { $($f:ident: $t:ty),+ $(,)? } $py:ident => $shape:tt) => {{
        $(let $f = $crate::field::Mirror::native($f, $py)?;)+
        $e::$v $shape
    }};
    (@pattern $e:ident::$v:ident ()) => { $e::$v };
    (@pattern $e:ident::$v:ident { $($f:ident: $t:ty),* $(,)? }) => { $e::$v { $($f),* } };
    (@bind $e:ident::$v:ident ()) => { $e::$v() };
    (@bind $e:ident::$v:ident { $($f:ident: $t:ty),* $(,)? }) => { $e::$v { $($f),* } };
    (@new $e:ident::$v:ident () $py:ident) => { $e::$v() };
    (@new $e:ident::$v:ident { $($f:ident: $t:ty),* $(,)? } $py:ident) => {
        $e::$v { $($f: <$t as $crate::field::Mirror>::from_native($py, $f)?),* }
    };
    (@native $e:ident::$v:ident () $py:ident) => { $e::$v };
    (@native $e:ident::$v:ident { $($f:ident: $t:ty),* $(,)? } $py:ident) => {
        $e::$v { $($f: $crate::field::Mirror::native($f, $py)?),* }
    };
    (@text $name:ident $v:ident () $py:ident) => {
        concat!(stringify!($name), ".", stringify!($v), "()").to_owned()
    };
    (@text $name:ident $v:ident { $($f:ident: $t:ty),+ $(,)? } $py:ident) => {{
        let fields = [$(format!("{}={}", stringify!($f), $crate::field::Mirror::repr($f, $py)?)),+];
        format!("{}.{}({})", stringify!($name), stringify!($v), fields.join(", "))
    }};
}

pub(crate) use mirror_enum;

/// A frozen output class. Each getter reads its field directly, or evaluates its conversion
/// against the stored value. Additional methods keep the class's own printed representation.
macro_rules! data_class {
    ($(#[$attr:meta])* pub(crate) struct $name:ident { $($fields:tt)* }
     repr($first:ident $(, $next:ident)*);) => {
        $(#[$attr])* pub(crate) struct $name { $($fields)* }
        #[pymethods]
        impl $name {
            fn __repr__(&self) -> String {
                format!(concat!(stringify!($name), "(", stringify!($first), "={}",
                    $(", ", stringify!($next), "={}"),*, ")"), self.$first $(, self.$next)*)
            }
        }
    };
    ($(#[$attr:meta])* pub(crate) struct $name:ident { $($fields:tt)* }
     repr($this:ident, $py:ident) -> $result:ty $body:block) => {
        $(#[$attr])* pub(crate) struct $name { $($fields)* }
        #[pymethods]
        impl $name {
            fn __repr__(&self, $py: Python<'_>) -> $result {
                let $this = self;
                $body
            }
        }
    };
    (
        $(#[$attr:meta])* pub(crate) struct $name:ident $storage:tt;
        read($this:ident, $py:ident) {
            $($(#[$doc:meta])* $field:ident: $ty:ty $(= $get:expr)?),* $(,)?
        }
        $($method:item)*
    ) => {
        $(#[$attr])* pub(crate) struct $name $storage;
        #[pymethods]
        impl $name {
            $(
                $(#[$doc])*
                #[getter]
                fn $field(&self, $py: Python<'_>) -> $ty {
                    let $this = self;
                    let _ = $py;
                    $crate::field::data_class!(@read $this $field $(= $get)?)
                }
            )*
            $($method)*
        }
    };
    (@read $this:ident $field:ident) => { $this.0.$field };
    (@read $this:ident $field:ident = $get:expr) => { $get };
}

pub(crate) use data_class;
