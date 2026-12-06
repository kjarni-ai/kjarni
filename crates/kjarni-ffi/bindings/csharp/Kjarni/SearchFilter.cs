using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Kjarni
{
    /// <summary>
    /// Which chunks a search may return, by their metadata. Every part left empty lets
    /// everything through.
    /// </summary>
    /// <example>
    /// <code>
    /// var filter = new SearchFilter
    /// {
    ///     Must = { ["lang"] = "en" },
    ///     MustNot = { ["draft"] = "true" },
    ///     Sources = { "reports/**/*.md", "*.txt" },
    /// };
    /// var hits = searcher.Search("my_index", "quarterly results", filter: filter);
    /// </code>
    /// </example>
    public sealed class SearchFilter
    {
        /// <summary>Pairs every result has.</summary>
        public Dictionary<string, string> Must { get; } = new Dictionary<string, string>();

        /// <summary>Groups of pairs: a result has every pair of at least one group.</summary>
        public List<Dictionary<string, string>> Should { get; } = new List<Dictionary<string, string>>();

        /// <summary>Pairs no result has.</summary>
        public Dictionary<string, string> MustNot { get; } = new Dictionary<string, string>();

        /// <summary><c>*</c> and <c>**</c> patterns, any one of which the result's source matches.</summary>
        public List<string> Sources { get; } = new List<string>();

        /// <summary>Whether the filter lets every chunk through.</summary>
        public bool IsEmpty => Must.Count == 0 && Should.Count == 0 && MustNot.Count == 0 && Sources.Count == 0;

        /// <summary>The filter as the JSON the native search options take.</summary>
        public string ToJson()
        {
            var sb = new StringBuilder("{\"must\":");
            Pairs(sb, Must);
            sb.Append(",\"should\":[");
            for (int i = 0; i < Should.Count; i++)
            {
                if (i > 0) sb.Append(',');
                Pairs(sb, Should[i]);
            }
            sb.Append("],\"must_not\":");
            Pairs(sb, MustNot);
            sb.Append(",\"sources\":[");
            for (int i = 0; i < Sources.Count; i++)
            {
                if (i > 0) sb.Append(',');
                String(sb, Sources[i]);
            }
            return sb.Append("]}").ToString();
        }

        private static void Pairs(StringBuilder sb, Dictionary<string, string> pairs)
        {
            sb.Append('{');
            bool first = true;
            foreach (var pair in pairs)
            {
                if (!first) sb.Append(',');
                first = false;
                String(sb, pair.Key);
                sb.Append(':');
                String(sb, pair.Value);
            }
            sb.Append('}');
        }

        private static void String(StringBuilder sb, string s)
        {
            sb.Append('"');
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20)
                            sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                        else
                            sb.Append(c);
                        break;
                }
            }
            sb.Append('"');
        }
    }
}
