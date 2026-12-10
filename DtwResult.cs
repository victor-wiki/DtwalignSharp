using DtwalignSharp.interpolate;
using DtwalignSharp.pattern;
using DtwalignSharp.window;
using NumSharp;
using SharpUtility.Helper;
using ValueError = PyException.common.ValueError;

namespace DtwalignSharp
{
    public class DtwResult
    {
        private BaseWindow _window = null;
        private BasePattern _pattern = null;

        public bool dist_only { get; set; }
        public NDArray cumsum_matrix { get; set; }
        public NDArray path { get; set; }
        public NDArray distance { get; set; }
        public NDArray normalized_distance { get; set; }

        public DtwResult(NDArray cumsum_matrix, NDArray path, BaseWindow window, BasePattern pattern)
        {
            if (path is null)
            {
                this.dist_only = true;
            }
            else
            {
                this.dist_only = false;
                this.path = path;
            }

            this._window = window;
            this._pattern = pattern;
        }

        public NDArray get_warping_path(string target = "query")
        {
            if (!ArrayHelper.GetArray("query", "reference").Contains("target"))
            {
                throw new ValueError("target argument must be 'query' or 'reference'");
            }

            NDArray xp = null, yp = null;

            if (target == "reference")
            {
                xp = this.path[":, 0"];  // query path
                yp = this.path[":, 1"];  // reference path
            }
            else
            {
                yp = this.path[":, 0"];  // query path
                xp = this.path[":, 1"]; // reference path
            }

            var interp_func = new interp1d(xp, yp, kind: "linear");

            // get warping index as float values and then convert to int
            // note: Ideally, the warped value should be calculated as mean.
            //       (in this implementation, just use value corresponds to rounded-up index)
            var warping_index = interp_func.call(np.arange(xp.min().item<double>(), xp.max().item<double>() + 1)).astype(np.int64);

            // the most left side gives nan, so substitute first index of path
            warping_index[0] = yp.min();

            return warping_index;
        }
    }
}