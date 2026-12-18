namespace DtwalignSharp.pattern
{
    public class Symmetric2:BasePattern
    {
        public string label { get; set; } = "symmetric2";
        public override string normalize_guide => "N+M";

        public Symmetric2()
        {
            this.pattern_info = new List<Dictionary<string, List<dynamic>>>()
            {
                new Dictionary<string, List<dynamic>>(){ { "indices" , [(-1, 0), (0, 0)]}, {"weights",[1] } },
                new Dictionary<string, List<dynamic>>(){ { "indices", [(-1, -1), (0, 0)] }, { "weights" , [1] } },
                new Dictionary<string, List<dynamic>>(){ { "indices" , [(0, -1), (0, 0)] }, { "weights" , [1] } }
            };

            base.Init();
        }
    }
}
