using DtwalignSharp.pattern;
using NumSharp;

namespace DtwalignSharp
{
    public class distance
    {
        internal static (NDArray, NDArray, long) _get_alignment_distance(NDArray D, BasePattern pattern, bool open_begin, bool open_end)
        {
            var dist = D[-1, -1];
            NDArray normalized_dist = null;
            var last_idx = -1l;

            if(pattern.is_normalizable)
            {
                var len_x = D.shape[0];
                var len_y = D.shape[1];

                if(open_begin)
                {
                    // ignore first row
                    len_x -= 1;
                }

                // get the last row of D
                var last_row = D["-1, :"];

                // normalize all value of last row
                var normalized_last_row = pattern._normalize(last_row, len_x, len_y);

                if(open_end)
                {
                    // if open-end, find index of last row
                    // that minimize alignment cost
                    last_idx = np.argmin(normalized_last_row);
                    dist = last_row[last_idx];
                    normalized_dist = normalized_last_row[last_idx];
                }
                else
                {
                    normalized_dist = normalized_last_row[-1];
                }
            }

            // check whether path can reach at end point with given constraint
            if((dist == np.inf).item<bool>())
            {
                throw new PyException.common.ValueError("no alignment path found");
            }

            return (dist, normalized_dist, last_idx);
        }
    }
}
