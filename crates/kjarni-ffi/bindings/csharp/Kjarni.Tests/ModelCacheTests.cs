using System;
using System.IO;
using Xunit;

namespace Kjarni.Tests
{
    /// <summary>
    /// Points the process at a temporary model cache, so these run alone, after the
    /// tests that load models from the real one.
    /// </summary>
    [CollectionDefinition("Model cache", DisableParallelization = true)]
    public class ModelCacheCollection
    {
    }

    /// <summary>
    /// Managing the cache: folder, bytes on disk, a partial download, delete, import,
    /// and creating a model without downloading it. Needs no network.
    /// </summary>
    [Collection("Model cache")]
    public class ModelCacheTests
    {
        private const string Name = "minilm-l6-v2";

        /// <summary>What a download of minilm-l6-v2 leaves: config, tokenizer and the
        /// smallest safetensors file.</summary>
        private static void WriteModel(string dir)
        {
            Directory.CreateDirectory(dir);
            var header = System.Text.Encoding.ASCII.GetBytes(
                "{\"w\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}");
            using (var w = new BinaryWriter(File.Create(Path.Combine(dir, "model.safetensors"))))
            {
                w.Write((ulong)header.Length);
                w.Write(header);
                w.Write(1f);
            }
            File.WriteAllText(Path.Combine(dir, "config.json"), "{}");
            File.WriteAllText(Path.Combine(dir, "tokenizer.json"), "{}");
        }

        [Fact]
        public void TheCacheCanBeListedImportedDeletedAndKeptOffline()
        {
            var cache = Directory.CreateTempSubdirectory("kjarni-cache-").FullName;
            var source = Directory.CreateTempSubdirectory("kjarni-import-").FullName;
            try
            {
                Models.SetCacheDir(cache);
                Assert.Equal(cache, Models.CacheDir);
                var folder = Models.Folder(Name);
                Assert.StartsWith(cache, folder);
                Assert.Equal(0, Models.BytesOnDisk(Name));
                Assert.False(Models.Delete(Name));

                // An interrupted download.
                Directory.CreateDirectory(folder);
                File.WriteAllBytes(Path.Combine(folder, "model.safetensors.part"), new byte[10]);
                Assert.True(Models.IsPartial(Name));
                Assert.Equal(10, Models.BytesOnDisk(Name));
                Assert.True(Models.Delete(Name));
                Assert.False(Directory.Exists(folder));

                // With automatic downloads off, a constructor throws at once.
                Assert.True(Models.AutoDownload);
                Models.AutoDownload = false;
                try
                {
                    var e = Assert.Throws<KjarniException>(() => new Embedder(model: Name, quiet: true));
                    Assert.Equal(KjarniErrorCode.ModelNotDownloaded, e.ErrorCode);
                    Assert.Contains("not downloaded", e.Message);
                }
                finally
                {
                    Models.AutoDownload = true;
                }

                // Import refuses a folder without weights, and takes a whole one.
                File.WriteAllText(Path.Combine(source, "config.json"), "{}");
                var refused = Assert.Throws<KjarniException>(() => Models.Import(Name, source));
                Assert.Equal(KjarniErrorCode.InvalidConfig, refused.ErrorCode);
                WriteModel(source);
                Models.Import(Name, source);
                Assert.True(Models.IsDownloaded(Name));
                Assert.False(Models.IsPartial(Name));
                Assert.True(Models.BytesOnDisk(Name) > 0);
                Assert.True(Models.Delete(Name));
                Assert.False(Models.IsDownloaded(Name));
            }
            finally
            {
                Models.SetCacheDir(null);
                Directory.Delete(cache, true);
                Directory.Delete(source, true);
            }
            Assert.NotEqual(cache, Models.CacheDir);
        }
    }
}
