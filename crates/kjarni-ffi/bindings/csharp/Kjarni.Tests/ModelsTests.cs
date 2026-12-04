using System;
using System.Collections.Generic;
using Xunit;

namespace Kjarni.Tests
{
    public class ModelsTests
    {
        [Fact]
        public void UnknownModelsAreErrors()
        {
            Assert.Throws<KjarniException>(() => Models.IsDownloaded("no-such-model"));
            Assert.Throws<KjarniException>(() => Models.DownloadBytes("no-such-model"));
            Assert.Throws<KjarniException>(() => Models.Download("no-such-model"));
        }

        [Fact]
        public void TheRegistryGivesAModelsSize()
        {
            Assert.Equal(397_000_000, Models.DownloadBytes(Models.SpeakerModel));
        }

        [SkippableFact]
        public void ADownloadedModelIsNotFetchedAgain()
        {
            Heavy.SkipIfSet();
            Skip.IfNot(Models.IsDownloaded("whisper-small"), "whisper-small is not downloaded");
            var reports = new List<DownloadProgress>();
            Models.Download("whisper-small", reports.Add);
            Assert.Empty(reports);
        }
    }
}
