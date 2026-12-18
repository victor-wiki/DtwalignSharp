using NumSharp;
using SharpUtility.Helper;

namespace DtwalignSharp
{
    public class cost
    {
        internal static NDArray _calc_cumsum_matrix_jit(NDArray X, NDArray w_list, NDArray p_ar, bool open_begin)
        {
            var len_x = X.shape[0];
            var len_y = X.shape[1];

            // cumsum matrix
            var D = np.ones((len_x, len_y), dtype: np.float64) * np.inf;

            if (open_begin)
            {
                X = np.vstack([np.zeros((1, X.shape[1])), X]);
                D = np.vstack([np.zeros((1, D.shape[1])), D]);
                w_list[":, 0"] += 1;
            }

            // number of patterns
            var num_pattern = p_ar.shape[0];

            // max pattern length
            var max_pattern_len = p_ar.shape[1];

            // pattern cost
            var pattern_cost = np.zeros(num_pattern, dtype: np.float64);

            // step cost
            var step_cost = np.zeros(max_pattern_len, dtype: np.float64);

            // number of cells
            var num_cells = w_list.shape[0];

            foreach (var cell_idx in RangeHelper.GetRange((int)num_cells))
            {
                var i = w_list[cell_idx, 0];
                var j = w_list[cell_idx, 1];

                if (i.item<long>() == 0l && j.item<long>() == 0l)
                {
                    D[i, j] = X[0, 0];

                    continue;
                }

                foreach (var pidx in RangeHelper.GetRange((int)num_pattern))
                {
                    NDArray pattern_index = null;
                    int ii = 0;
                    int jj = 0;

                    // calculate local cost for each pattern
                    foreach (var sidx in RangeHelper.GetRange(1, (int)max_pattern_len))
                    {
                        // calculate step cost of pair-wise cost matrix
                        pattern_index = p_ar[pidx, sidx, "0:2"];
                        ii = (int)(i + pattern_index[0]);
                        jj = (int)(j + pattern_index[1]);

                        if (ii < 0 || jj < 0)
                        {
                            step_cost[sidx] = np.inf;

                            continue;
                        }
                        else
                        {
                            step_cost[sidx] = X[ii, jj] * p_ar[pidx, sidx, 2];
                        }
                    }

                    pattern_index = p_ar[pidx, 0, "0:2"];

                    ii = (int)(i + pattern_index[0]);
                    jj = (int)(j + pattern_index[1]);

                    if(ii < 0 || jj< 0)
                    {
                        pattern_cost[pidx] = np.inf;

                        continue;
                    }

                    pattern_cost[pidx] = D[ii, jj] + step_cost.sum();
                }

                var min_cost = pattern_cost.min();

                if((min_cost != np.inf).item<bool>())
                {
                    D[i, j] = min_cost;
                }
            }

            return D;
        }
    }
}
