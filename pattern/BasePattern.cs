using NumSharp;
using SharpUtility.Helper;
using System.Data;

namespace DtwalignSharp.pattern
{
    /// <summary>
    /// Step pattern base class.
    /// </summary>
    public class BasePattern
    {
        public int num_pattern { get; set; }
        public int max_pattern_len { get; set; }
        public virtual string normalize_guide => "none";
        public bool is_normalizable => this.normalize_guide != "none";
        public NDArray array { get; set; }

        public List<Dictionary<string, List<dynamic>>> pattern_info { get; set; }

        public BasePattern()
        {

        }

        protected void Init()
        {
            // number of patterns
            this.num_pattern = this.pattern_info.Count;
            
            // max length of pattern
            this.max_pattern_len = this.pattern_info.Select(pi => pi["indices"].Count).Max();
               
            this._get_array();
        }

        private void _get_array()
        {
            var array = np.zeros(new Shape(this.num_pattern, this.max_pattern_len, 3), dtype: np.float32);

            foreach(var pidx in RangeHelper.GetRange(this.num_pattern))
            {
                var pattern_len = this.pattern_info[pidx]["indices"].Count;

                foreach(var sidx in RangeHelper.GetRange(pattern_len))
                {
                    array[pidx, sidx, "0:2"] = (TupleHelper.GetTupleItems(this.pattern_info[pidx]["indices"][sidx]) as List<object>).Select(item=> (int)item).ToArray();

                    if(sidx == 0)
                    {
                        array[pidx, sidx, 2] = np.nan;
                    }
                    else
                    {
                        array[pidx, sidx, 2] = this.pattern_info[pidx]["weights"][sidx - 1];
                    }
                }
            }

            this.array = array;
        }

        internal NDArray _normalize(NDArray row, long n, long m)
        {
            if(!this.is_normalizable)
            {
                return null;
            }

            if(this.normalize_guide == "N+M")
            {
                return row *1.0 / (n + np.arange(1, m + 1));
            }
            else if(this.normalize_guide == "N")
            {
                return row *1.0 / n;
            }
            else if(this.normalize_guide == "M")
            {
                return row * 1.0 / np.arange(1, m + 1);
            }
            else
            {
                throw new Exception();
            }
        }
    }
}
