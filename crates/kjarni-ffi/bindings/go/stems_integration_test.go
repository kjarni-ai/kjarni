//go:build integration

package kjarni

import (
	"os"
	"path/filepath"
	"testing"
)

func power(c []float32) float64 {
	sum := 0.0
	for _, v := range c {
		sum += float64(v) * float64(v)
	}
	return sum / float64(len(c))
}

func TestStemSeparatorSplitsAFileIntoFourStems(t *testing.T) {
	skipHeavy(t)
	s, err := NewStemSeparator(StemQualityDefault, WithQuiet(true))
	if err != nil {
		t.Fatalf("NewStemSeparator: %v", err)
	}
	defer s.Close()
	wav := repoFixture(t, "crates/kjarni/tests/fixtures/drums_120bpm.wav")
	calls := 0
	if _, err := s.SeparateFile(wav, func(done, total int) bool { calls++; return false }); err == nil || calls != 1 {
		t.Fatalf("returning false: err %v after %d calls", err, calls)
	}
	song, err := s.SeparateFile(wav, nil)
	if err != nil {
		t.Fatalf("SeparateFile: %v", err)
	}
	names := []string{"vocals", "drums", "bass", "other"}
	if len(song.Stems) != 4 || song.SampleRate != 22050 || song.Duration() != 12 {
		t.Fatalf("%d stems at %d Hz over %v s", len(song.Stems), song.SampleRate, song.Duration())
	}
	for i, st := range song.Stems {
		if st.Name != names[i] || len(st.Left) != 12*22050 || len(st.Right) != 12*22050 {
			t.Errorf("stem %d: %s with %d/%d samples", i, st.Name, len(st.Left), len(st.Right))
		}
	}
	if d, v := power(song.Get("drums").Left), power(song.Get("vocals").Left); d < 1e4*v {
		t.Errorf("drums %g not far above vocals %g", d, v)
	}
	dir := t.TempDir()
	paths, err := song.WriteWAVs(dir)
	if err != nil {
		t.Fatalf("WriteWAVs: %v", err)
	}
	if paths[1] != filepath.Join(dir, "drums.wav") {
		t.Errorf("paths %v", paths)
	}
	if b, err := os.ReadFile(paths[1]); err != nil || string(b[:4]) != "RIFF" {
		t.Errorf("drums.wav: %v", err)
	}
}

func TestStemSeparatorRefusesBadArguments(t *testing.T) {
	if _, err := NewStemSeparator(StemQuality(9)); err == nil {
		t.Error("quality 9 was accepted")
	}
}
