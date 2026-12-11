using System;
using System.IO;
using System.Linq;
using Xunit;

namespace Kjarni.Tests
{
    public class SearchTests : IDisposable
    {
        private readonly TempDir _docs = new TempDir("kjarni_cs_docs");
        private readonly string _index;

        public SearchTests()
        {
            File.WriteAllText(Path.Combine(_docs.Path, "cats.txt"), "Cats are small carnivorous mammals that purr and chase mice.");
            File.WriteAllText(Path.Combine(_docs.Path, "rust.md"), "Rust is a systems programming language focused on memory safety.");
            File.WriteAllText(Path.Combine(_docs.Path, "bread.txt"), "Sourdough bread is leavened with a starter of wild yeast.");
            File.WriteAllText(Path.Combine(_docs.Path, "skip.log"), "This file has an extension that is not indexed.");
            _index = Path.Combine(_docs.Path, "index");
        }

        public void Dispose() => _docs.Dispose();

        private static bool FromFile(SearchResult r, string name) =>
            r.Metadata.Values.Any(v => v?.ToString()?.Contains(name) == true);

        [Fact]
        public void IndexAddAndSearch()
        {
            using var indexer = new Indexer(extensions: new[] { "txt", "md" }, quiet: true);
            var stats = indexer.Create(_index, new[] { _docs.Path });
            Assert.Equal(3, stats.DocumentsIndexed);
            Assert.Equal(384, stats.Dimension);

            var again = Assert.Throws<KjarniException>(() => indexer.Create(_index, new[] { _docs.Path }));
            Assert.NotEqual(KjarniErrorCode.Ok, again.ErrorCode);
            indexer.Create(_index, new[] { _docs.Path }, force: true);

            var tea = Path.Combine(_docs.Path, "tea.txt");
            File.WriteAllText(tea, "Green tea is brewed from unoxidised leaves of the tea plant.");
            Assert.True(indexer.Add(_index, new[] { tea }) >= 1);

            using var searcher = new Searcher(quiet: true);
            Assert.False(searcher.HasReranker);

            var hits = searcher.Search(_index, "feline pets");
            Assert.NotEmpty(hits);
            Assert.Contains("cats", hits[0].Text, StringComparison.OrdinalIgnoreCase);
            Assert.True(FromFile(hits[0], "cats.txt"));

            var semantic = searcher.Search(_index, "a drink made from leaves", mode: SearchMode.Semantic, topK: 1);
            Assert.Single(semantic);
            Assert.Contains("tea", semantic[0].Text, StringComparison.OrdinalIgnoreCase);

            var keyword = searcher.Search(_index, "sourdough", mode: SearchMode.Keyword);
            Assert.NotEmpty(keyword);
            Assert.Contains("sourdough", keyword[0].Text, StringComparison.OrdinalIgnoreCase);

            var filtered = searcher.Search(_index, "programming", sourcePattern: "*.md");
            Assert.NotEmpty(filtered);
            Assert.All(filtered, r => Assert.True(FromFile(r, "rust.md")));

            var either = searcher.Search(_index, "programming", filter: new SearchFilter { Sources = { "cats.txt", "tea.txt" } });
            Assert.NotEmpty(either);
            Assert.All(either, r => Assert.False(FromFile(r, "rust.md")));
            Assert.Empty(searcher.Search(_index, "cats", filter: new SearchFilter { Must = { ["chunk_index"] = "99" } }));

            Assert.Throws<KjarniException>(() => searcher.Search(Path.Combine(_docs.Path, "nope"), "x"));

            var bread = Path.Combine(_docs.Path, "bread.txt");
            Assert.Equal(1, Indexer.Remove(_index, new[] { bread }));
            Assert.Empty(searcher.Search(_index, "sourdough", mode: SearchMode.Keyword));
            Assert.NotEmpty(searcher.Search(_index, "purr", mode: SearchMode.Keyword));
            Assert.Equal(0, Indexer.Remove(_index, new[] { bread }));
            Assert.Throws<KjarniException>(() => Indexer.Remove(Path.Combine(_docs.Path, "nope"), new[] { bread }));
        }

        [Fact]
        public void SyncEmbedsOnlyNewAndChangedFilesAndDropsDeletedOnes()
        {
            using var home = new TempDir("kjarni_cs_sync");
            var index = Path.Combine(home.Path, "index");
            using var indexer = new Indexer(extensions: new[] { "txt", "md" }, quiet: true);

            Assert.Equal(new SyncStats(3, 0, 0, 0, 3), indexer.Sync(index, new[] { _docs.Path }));
            Assert.Equal(new SyncStats(0, 0, 0, 3, 0), indexer.Sync(index, new[] { _docs.Path }));

            var cats = Path.Combine(_docs.Path, "cats.txt");
            File.WriteAllText(cats, "Cats sleep most of the day.");
            File.SetLastWriteTimeUtc(cats, DateTime.UtcNow.AddMinutes(1));
            File.Delete(Path.Combine(_docs.Path, "bread.txt"));
            var progress = 0;
            Assert.Equal(new SyncStats(0, 1, 1, 1, 1), indexer.Sync(index, new[] { _docs.Path }, _ => progress++));
            Assert.True(progress > 0);

            using var searcher = new Searcher(quiet: true);
            Assert.Empty(searcher.Search(index, "sourdough", mode: SearchMode.Keyword));
            Assert.Equal("Cats sleep most of the day.", Assert.Single(searcher.Search(index, "cats", mode: SearchMode.Keyword)).Text);
            Assert.Equal(2, Indexer.GetInfo(index).DocumentCount);
        }
    }
}
