using Xunit;

namespace Kjarni.Tests
{
    public class SearchFilterTests
    {
        [Fact]
        public void AnEmptyFilterIsEmpty()
        {
            Assert.True(new SearchFilter().IsEmpty);
            Assert.False(new SearchFilter { Sources = { "*.md" } }.IsEmpty);
        }

        [Fact]
        public void JsonHasEveryPartAndEscapesText()
        {
            var filter = new SearchFilter
            {
                Must = { ["say \"hi\""] = "a\\b\n" },
                Should = { new() { ["kind"] = "note" } },
                MustNot = { ["draft"] = "true" },
                Sources = { "*.md" },
            };
            Assert.Equal(
                "{\"must\":{\"say \\\"hi\\\"\":\"a\\\\b\\n\"},\"should\":[{\"kind\":\"note\"}],"
                + "\"must_not\":{\"draft\":\"true\"},\"sources\":[\"*.md\"]}",
                filter.ToJson());
        }
    }
}
