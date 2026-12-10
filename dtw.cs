using DtwalignSharp.pattern;
using DtwalignSharp.window;
using NumSharp;
using ValueError = PyException.common.ValueError;

namespace DtwalignSharp
{
    public class dtw
    {
        /// <summary>
        /// Perform dtw using pre-computed pair-wise distance matrix.
        /// </summary>
        /// <param name="X">Pre-computed pair-wise distance matrix.</param>
        /// <param name="window_type"></param>
        /// <param name="window_size"></param>
        public static DtwResult dtw_from_distance_matrix(NDArray X, string window_type = "none", string step_pattern = "symmetric2", int? window_size = null,
            bool dist_only = false, bool open_begin = false, bool open_end = false)
        {
            var len_x = X.shape[0];
            var len_y = X.shape[1];

            var window = _get_window(window_type, window_size, (int)len_x, (int)len_y);
            var pattern = _get_pattern(step_pattern);

            return dtw_low(X, window, pattern, dist_only, open_begin, open_end);
        }

        /// <summary>
        /// Low-level dtw interface.
        /// </summary>
        /// <param name="X"></param>
        /// <param name="window"></param>
        /// <param name="pattern"></param>
        /// <param name="dist_only"></param>
        /// <param name="open_begin"></param>
        /// <param name="open_end"></param>
        /// <returns></returns>
        public static dynamic dtw_low(NDArray X, BaseWindow window, BasePattern pattern, bool dist_only = false, bool open_begin = false, bool open_end = false)
        {
            // validation
            if((X[X < 0].sum() != 0).item<bool>())
            {
                throw new ValueError("pair-wise cost matrix must NOT contain negative values");
            }

            if(open_begin)
            {
                if(!(pattern.normalize_guide == "N"))
                {
                    throw new ValueError("open-begin alignment requires 'N' normalizable step pattern");
                }
            }

            if(open_end)
            {
                if(!pattern.is_normalizable)
                {
                    throw new ValueError("open-end alignment requires normalizable step pattern");
                }
            }

            // compute cumsum distance matrix
            var D = cost._calc_cumsum_matrix_jit(X, window.list, pattern.array, open_begin);

            // get alignment distance
            var (dist, normalized_dist, last_idx) = distance._get_alignment_distance(D, pattern, open_begin, open_end);

            NDArray path = null;

            if(dist_only)
            {
                path = null;

                if(open_begin)
                {
                    D = D["1:, :"];
                }
            }
            else
            {
                // backtrack to obtain warping path
                path = backtrack._backtrack_jit(D, pattern.array, last_idx);

                if(open_begin)
                {
                    D = D["1:, :"];
                    path = path["1:, :"];
                    path[":, 0"] -= 1;
                }
            }

            var result = new DtwResult(D, path, window, pattern);

            // set distance properties
            result.distance = dist;
            result.normalized_distance = normalized_dist;

            return result;
        }

        private static BaseWindow _get_window(string window_type, int? window_size, int len_x, int len_y)
        {
            if (window_type == "none")
            {
                return new NoWindow(len_x, len_y);
            }

            throw new NotImplementedException("given window type not supported");
        }

        public static BasePattern _get_pattern(string pattern_str)
        {
            if (pattern_str == "symmetric2")
            {
                return new Symmetric2();
            }

            throw new NotImplementedException("given step pattern not supported");
        }
    }
}
