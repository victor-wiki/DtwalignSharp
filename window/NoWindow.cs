using NumSharp;

namespace DtwalignSharp.window
{
    public class NoWindow : BaseWindow
    {
        public string label { get; set; } = "no window";

        public NDArray matrix { get; set; }
        public override NDArray list { get; set; }

        public NoWindow(int len_x, int len_y)
        {
            this._gen_window(len_x, len_y);
        }

        private void _gen_window(int len_x, int len_y)
        {
            this.matrix = np.ones([len_x, len_y], dtype: np.@bool);
            this.list = np.argwhere(this.matrix == true);
        }
    }
}
