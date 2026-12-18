using NumSharp;
using SharpUtility.Helper;
using ValueError = PyException.common.ValueError;

namespace DtwalignSharp.interpolate
{
    public class Interpolator1D
    {
        protected int? _y_axis = null;
        protected Shape? _y_extra_shape = null;
        private DType dtype { get; set; }

        public Interpolator1D(NDArray xi = null, NDArray yi = null, int? axis = null)
        {
            this._y_axis = axis;
            this._y_extra_shape = null;
            this.dtype = null;

            if (yi is not null)
            {
                this._set_yi(yi, xi: xi, axis: axis);
            }
        }

        public NDArray call(NDArray x)
        {
            long[] x_shape = null;

            (x, x_shape) = this._prepare_x(x);

            var y = this._evaluate(x);

            return this._finish_y(y, x_shape);
        }

        private void _set_yi(NDArray yi, NDArray xi = null, int? axis = null)
        {
            if (axis is null)
            {
                axis = this._y_axis;
            }

            if (axis is null)
            {
                throw new ValueError("no interpolation axis specified");
            }

            yi = np.asarray(yi);

            var shape = yi.shape;

            if (shape.Length == 0)
            {
                shape = [1];
            }

            if (xi is not null && (axis.Value == -1 ? shape.LastOrDefault() : shape[axis.Value]) != xi.__len__())
            {
                throw new ValueError("x and y arrays must be equal in length along " +
                                     "interpolation axis.");
            }

            this._y_axis = (axis % yi.ndim);
            this._y_extra_shape = new Shape(EnumerableHelper.Concat(this._y_axis.Value == -1 ? [yi.shape.LastOrDefault()] : yi.shape.Take(this._y_axis.Value),
                                  yi.shape.Skip(this._y_axis.Value + 1)).ToArray());
            this.dtype = null;
            this._set_dtype(yi.dtype);
        }

        private void _set_dtype(DType dtype, bool union = false)
        {
            if (np.issubdtype(dtype, np.complexfloating) || np.issubdtype(this.dtype, np.complexfloating))
            {
                this.dtype = np.complex128;
            }
            else
            {
                if (!union || this.dtype != np.complex128)
                {
                    this.dtype = np.float64;
                }
            }
        }

        protected virtual NDArray _evaluate(NDArray x_new)
        {
            throw new NotImplementedException();
        }

        /// <summary>
        /// Reshape interpolated y back to an N-D array similar to initial y
        /// </summary>
        /// <param name="y"></param>
        /// <param name="x_shape"></param>
        /// <param name=""></param>
        private NDArray _finish_y(NDArray y, long[] x_shape)
        {
            y = y.reshape(new Shape(EnumerableHelper.Concat(x_shape, this._y_extra_shape.Value.Dimensions)));

            if (this._y_axis != 0 && x_shape.Length != 0)
            {
                var nx = x_shape.Length;
                var ny = this._y_extra_shape.Value.Dimensions.Length;

                var s = EnumerableHelper.Concat(RangeHelper.GetRange(nx, nx + this._y_axis.Value), RangeHelper.GetRange(nx),
                      RangeHelper.GetRange(nx + this._y_axis.Value, nx + ny)).ToArray();

                y = y.transpose(s);
            }

            return y;
        }

        /// <summary>
        /// Reshape input x array to 1-D
        /// </summary>
        /// <param name="x"></param>
        private (NDArray, long[]) _prepare_x(NDArray x)
        {
            x = _asarray_validated(x, check_finite: false, as_inexact: true);

            var x_shape = x.shape;

            return (x.ravel(), x_shape);
        }

        /// <summary>
        /// Helper function for SciPy argument validation.
        /// </summary>
        /// <param name="a"></param>
        /// <param name="check_finite"></param>
        /// <param name="sparse_ok"></param>
        /// <param name="objects_ok"></param>
        /// <param name="mask_ok"></param>
        /// <param name="as_inexact"></param>
        /// <returns></returns>
        private NDArray _asarray_validated(NDArray a, bool check_finite = true, bool sparse_ok = false, bool objects_ok = false, bool mask_ok = false, bool as_inexact = false)
        {
            if (!sparse_ok)
            {
                ////to do
            }

            if (!mask_ok)
            {
                ////to do
            }

            a = get_array(a, check_finite);

            if (!objects_ok)
            {
                ////to do
            }

            if (as_inexact)
            {
                a = get_array(a, check_finite, dtype: np.float64);
            }

            return a;
        }

        private NDArray get_array(NDArray a, bool check_finite, DType dtype = null)
        {
            if (check_finite)
            {
                return np.asarray_chkfinite(a, dtype);
            }
            else
            {
                return np.asarray(a, dtype);
            }
        }
    }
}
