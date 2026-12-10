using NumSharp;
using SharpUtility.Helper;

namespace DtwalignSharp
{
    public class backtrack
    {
        internal static NDArray _backtrack_jit(NDArray D, NDArray p_ar, long last_idx = -1)
        {
            // number of patterns
            var num_pattern = p_ar.shape[0];

            // initialize index
            var i = D.shape[0];
            var j = D.shape[1];

            i -= 1;

            if(last_idx == -1)
            {
                j -= 1;
            }
            else
            {
                j = last_idx;
            }

            // alignment path
            var path = np.array(([i, j]), dtype: np.int64);

            // cache to memorize D
            var D_cache = np.ones(num_pattern, dtype: np.float64) * np.inf;

            while(true)
            {
                if(i == 0 && j == 0)
                {
                    break;
                }

                foreach(var pidx in RangeHelper.GetRange((int)num_pattern))
                {
                    // get D value corresponds to end of pattern node
                    var pattern_index = p_ar[pidx, 0, 0..2];
                    var ii = (int)(i + pattern_index[0]);
                    var jj = (int)(j + pattern_index[1]);

                    if(ii < 0 || jj< 0)
                    {
                        D_cache[pidx] = np.inf;
                    }
                    else
                    {
                        D_cache[pidx] = D[ii, jj];
                    }                   
                }

                if ((D_cache == np.inf).all().item<bool>())
                {
                    // break if there is no direction can be taken
                    break;
                }

                // find path minimize D_chache
                var min_pattern_idx = np.argmin(D_cache);

                // get where pattern passed
                var path_to_add = _get_local_path(D, p_ar[$"{min_pattern_idx}, :, :"], i, j);

                // concatenate
                path = np.vstack([path, path_to_add]);

                i += p_ar[min_pattern_idx, 0, 0].item<long>();
                j += p_ar[min_pattern_idx, 0, 1].item<long>();
            }

            return path["::- 1"];
        }

        private static NDArray _get_local_path(NDArray D, NDArray p_ar, long i, long j)
        {
            var weight_col = p_ar[":, 2"];
            var step_selector = np.where(weight_col != 0)[0];

            // note: starting point of pattern was already added
            step_selector = step_selector[":-1"];

            // initialize local path
            var local_path = np.ones((step_selector.size, 2), dtype: np.int64) * -1;

            foreach(var sidx in step_selector)
            {
                // memorize where passed
                var pattern_index = p_ar[sidx, 0..2];

                var ii = (int)(i + pattern_index[0]);
                var jj = (int)(j + pattern_index[1]);

                local_path[$"{sidx},:"] =new[] { ii, jj };
            }

            return local_path["::- 1"];
        }
    }
}
