using NumSharp;
using SharpUtility.Extension;
using SharpUtility.Helper;
using System.Data;
using System.Runtime.CompilerServices;
using ValueError = PyException.common.ValueError;

namespace DtwalignSharp.interpolate
{
    public class interp1d : Interpolator1D
    {
        private dynamic _fill_value_orig = null;
        private bool _extrapolate = false;
        private string _kind = null;
        private NDArray _y = null;
        private NDArray _fill_value_below = null;
        private NDArray _fill_value_above = null;
        private Delegate _call = null;

        public NDArray x { get; set; }
        public NDArray y { get; set; }
        public bool copy { get; set; }
        public int axis { get; set; }
        public bool? bounds_error { get; set; }

        public dynamic fill_value
        {
            get => this._fill_value_orig;
            set
            {
                // extrapolation only works for nearest neighbor and linear methods
                var _fill_value = value;

                if (_do_extrapolate(_fill_value))
                {
                    this._check_and_update_bounds_error_for_extrapolation();
                    this._extrapolate = true;
                }
                else
                {
                    var broadcast_shape = EnumerableHelper.Concat(this.y.shape.Take(this.axis), this.y.shape.Skip(this.axis + 1)).ToArray();

                    if (broadcast_shape.Length == 0)
                    {
                        broadcast_shape = [1];
                    }

                    NDArray[] below_above = null;

                    // it's either a pair (_below_range, _above_range) or a single value
                    // for both above and below range
                    if (ObjectHelper.IsTuple(_fill_value) && (_fill_value as ITuple).Length ==2)
                    {
                        below_above = [ np.asarray(_fill_value.Item1), np.asarray(_fill_value.Item2) ];
                        string[] names = ["fill_value (below)", "fill_value (above)"];

                        foreach(var ii in RangeHelper.GetRange(2))
                        {
                            below_above[ii] = _check_broadcast_up_to(below_above[ii], broadcast_shape, names[ii]);
                        }
                    }
                    else
                    {
                        _fill_value = np.asarray(_fill_value);
                        var upto = _check_broadcast_up_to(_fill_value, broadcast_shape, "fill_value");
                        below_above = RangeHelper.GetRange(2).Select(item=>upto as NDArray).ToArray();
                    }

                    this._fill_value_below = below_above[0];
                    this._fill_value_above = below_above[1];

                    this._extrapolate = false;

                    if(this.bounds_error is null)
                    {
                        this.bounds_error = true;
                    }
                }

                // backwards compat: fill_value was a public attr; make it writeable
                this._fill_value_orig = _fill_value;
            }
        }

        /// <summary>
        /// Helper to check that arr_from broadcasts up to shape_to
        /// </summary>
        /// <param name="arr_from"></param>
        /// <param name="shape_to"></param>
        /// <returns></returns>
        private NDArray _check_broadcast_up_to(NDArray arr_from, long[] shape_to, string name)
        {
            var shape_from = arr_from.shape;

            if(shape_to.Length >= shape_from.Length)
            {
                bool breaked = false;

                foreach(var (t, f) in Enumerable.Reverse(shape_to).Zip(Enumerable.Reverse(shape_from)))
                {
                    if(f != 1 && f != t)
                    {
                        breaked = true;
                        break;
                    }
                    
                }

                if(!breaked) // all checks pass, do the upcasting that we need later
                {
                    if (arr_from.size != 1 && !arr_from.shape.SequenceEqual(shape_to))
                    {
                        arr_from = np.ones(shape_to, arr_from.dtype) * arr_from;
                    }

                    return arr_from.ravel();
                }
            }

            // at least one check failed
            throw new ValueError($" {name} argument must be able to broadcast up " +
                $"to shape {shape_to} but had shape {shape_from}");
        }

        public interp1d(NDArray x, NDArray y, dynamic kind = null, int axis = -1, bool copy = true, bool? bounds_error = null, dynamic fill_value = null, bool assume_sorted = false) : base(xi: x, yi: y, axis: axis)
        {
            fill_value ??= np.nan;
            kind ??= "linear";

            this.bounds_error = bounds_error; // used by fill_value setter

            // `copy` keyword semantics changed in NumPy 2.0, once that is
            // the minimum version this can use `copy=None`.
            this.copy = copy;

            if (!copy)
            {
                this.copy = false; //// copy_if_needed ////to do
            }

            int order = 0;

            if (kind is string && ArrayHelper.GetArray("zero", "slinear", "quadratic", "cubic").Contains(kind as string))
            {
                var dict = new Dictionary<string, int>() { { "zero", 0 }, { "slinear", 1 }, { "quadratic", 2 }, { "cubic", 3 } };

                order = dict[kind];

                kind = "spline";
            }
            else if (kind is int)
            {
                order = kind;
                kind = "spline";
            }
            else if (kind is string && !ArrayHelper.GetArray("linear", "nearest", "nearest-up", "previous", "next").Contains(kind as string))
            {
                throw new NotImplementedException($"{kind} is unsupported: Use fitpack " +
                    "routines for other types.");
            }

            x = np.array(x, copy: this.copy);
            y = np.array(y, copy: this.copy);

            if (!assume_sorted)
            {
                var ind = np.argsort(x /*,kind : "mergesort"*/); ////to do

                x = x[ind];
                y = np.take(y, ind, axis: axis);
            }

            if (x.ndim != 1)
            {
                throw new ValueError("the x array must have exactly one dimension.");
            }

            if (y.ndim == 0)
            {
                throw new ValueError("the y array must have at least one dimension.");
            }

            this.axis = axis % y.ndim;

            // Interpolation goes internally along the first axis
            this.y = y;
            this._y = this._reshape_yi(this.y);
            this.x = x;

            this._kind = kind;

            int minval = 0;

            // Adjust to interpolation kind; store reference to *unbound*
            // interpolation methods, in order to avoid circular references to this
            // stored in the bound instance methods, and therefore delayed garbage
            // collection.  See: https://docs.python.org/reference/datamodel.html
            if (ArrayHelper.GetArray("linear", "nearest", "nearest-up", "previous", "next").Contains(this._kind))
            {
                // Make a "view" of the y array that is rotated to the interpolation axis.
                minval = 1;

                // Check if we can delegate to numpy.interp (2x-10x faster).
                var np_dtypes = new string[] { np.float64.name, np.int32.name, np.int64.name };

                var cond = np_dtypes.Contains(this.x.dtype.name) && np_dtypes.Contains(this.y.dtype.name);
                cond = cond && this.y.ndim == 1;
                cond = cond && !_do_extrapolate(fill_value);

                if (cond)
                {
                    this._call = this._call_linear_np;
                }
                else
                {
                    this._call = this._call_linear;
                }
            }
            else
            {
                minval = order + 1;

                var rewrite_nan = false;
                var xx = this.x;
                var yy = this._y;

                if (order > 1)
                {
                    // Quadratic or cubic spline. If input contains even a single
                    // nan, then the output is all nans. We cannot just feed data
                    // with nans to make_interp_spline because it calls LAPACK.
                    // So, we make up a bogus x and y with no nans and use it
                    // to get the correct shape of the output, which we then fill
                    // with nans.
                    // For slinear or zero order spline, we just pass nans through.
                    var mask = np.isnan(this.x);

                    if (mask.any().item<bool>())
                    {
                        var sx = this.x[~mask];

                        if (sx.size == 0)
                        {
                            throw new ValueError("`x` array is all-nan");
                        }

                        xx = np.linspace(np.nanmin(this.x).item<double>(), np.nanmax(this.x).item<double>(), this.x.__len__());

                        rewrite_nan = true;
                    }

                    if (np.isnan(this._y).any().item<bool>())
                    {
                        yy = np.ones_like(this._y);
                        rewrite_nan = true;
                    }
                }

                ////to do
            }

            if (this.x.__len__() < minval)
            {
                throw new ValueError($"x and y arrays must have at least {minval} entries");
            }

            this.fill_value = fill_value; // calls the setter, can modify bounds_err
        }

        private NDArray _call_linear_np(NDArray x_new)
        {
            return np.interp(x_new, this.x, this.y);
        }

        private NDArray _call_linear(NDArray x_new)
        {
            // 2. Find where in the original data, the values to interpolate
            // would be inserted.
            // Note: If x_new[n] == x[m], then m is returned by searchsorted.
            var x_new_indices = np.searchsorted(this.x, x_new);

            // 3. Clip x_new_indices so that they are within the range of
            // this.x indices and at least 1. Removes mis-interpolation
            // of x_new[n] = x[0]
            x_new_indices = x_new_indices.clip(1, this.x.__len__() - 1).astype(np.int32);

            // 4. Calculate y_new using de Boor's algorithm for linear interpolation.
            var lo = x_new_indices - 1;
            var hi = x_new_indices;

            var x_lo = this.x[lo];
            var x_hi = this.x[hi];
            var y_lo = this._y[lo];
            var y_hi = this._y[hi];

            // Note that the following expression relies on the specifics of the
            // broadcasting semantics.
            var y_new = ((x_new - x_lo) / (x_hi - x_lo))[":, None"] * y_hi + ((x_hi - x_new) / (x_hi - x_lo))[":, None"] * y_lo;

            return y_new;
        }

        /// <summary>
        /// Helper to check if fill_value == "extrapolate" without warnings
        /// </summary>
        /// <param name="fill_value"></param>
        /// <returns></returns>
        private bool _do_extrapolate(dynamic fill_value)
        {
            return fill_value is string && fill_value == "extrapolate";
        }

        private NDArray _reshape_yi(NDArray yi, bool check = false)
        {
            yi = np.moveaxis(np.asarray(yi), this._y_axis.Value, 0);

            if (check && !yi.shape.Skip(1).SequenceEqual(this._y_extra_shape.Value.Dimensions))
            {
                var ok_shape = $"{this._y_extra_shape.Value.Dimensions.TakeLast(this._y_axis.Value).ToFridenlyString()} + (N,) {this._y_extra_shape.Value.Dimensions.SkipLast(this._y_axis.Value).ToFridenlyString()}";

                throw new ValueError($"Data must be of shape {ok_shape}");
            }

            return yi.reshape((yi.shape[0], -1));
        }

        protected override NDArray _evaluate(NDArray x_new)
        {
            // 1. Handle values in x_new that are outside of x. Throw error,
            // or return a list of mask array indicating the outofbounds values.
            // The behavior is set by the bounds_error variable.
            x_new = np.asarray(x_new);

            var y_new = this._call.DynamicInvoke(x_new) as NDArray;

            if (!this._extrapolate)
            {
                var (below_bounds, above_bounds) = this._check_bounds(x_new);

                if(y_new.__len__()>0)
                {
                    // Note fill_value must be broadcast up to the proper size
                    // and flattened to work here
                    y_new[below_bounds] = this._fill_value_below;
                    y_new[above_bounds] = this._fill_value_above;
                }
            }

            return y_new;
        }

        /// <summary>
        /// Check the inputs for being in the bounds of the interpolated data.
        /// </summary>
        /// <param name="x_new"></param>
        /// <returns></returns>
        private (NDArray, NDArray) _check_bounds(NDArray x_new)
        {
            // If this.bounds_error is True, we raise an error if any x_new values
            // fall outside the range of x. Otherwise, we return an array indicating
            // which values are outside the boundary region.
            var below_bounds = x_new < this.x[0];
            var above_bounds = x_new > this.x[-1];

            if(this.bounds_error == true && below_bounds.any().item<bool>())
            {
                var below_bounds_value = x_new[np.argmax(below_bounds)];

                throw new ValueError($"A value ({below_bounds_value}) in x_new is below " +
                    $"the interpolation range's minimum value ({this.x[0]}).");
            }

            if(this.bounds_error == true && above_bounds.any().item<bool>())
            {
                var above_bounds_value = x_new[np.argmax(above_bounds)];

                throw new ValueError($"A value ({above_bounds_value}) in x_new is above " +
                    $"the interpolation range's maximum value ({this.x[-1]}).");
            }

            // !! Should we emit a warning if some values are out of bounds?
            // !! matlab does not.
            return (below_bounds, above_bounds);
        }

        private void _check_and_update_bounds_error_for_extrapolation()
        {
            if (this.bounds_error == true)
            {
                throw new ValueError("Cannot extrapolate and raise at the same time.");
            }

            this.bounds_error = false;
        }
    }
}
