//go:build integration

package kjarni

import (
	"math"
	"testing"
)

// beat_this 1.1.0's own times for drums_120bpm.wav with the small model (the
// Rust tests pin the same values from the same reference run).
var drumDownbeats = []float64{0.26, 2.26, 4.26, 6.26, 8.26, 10.26}

func TestBeatTrackerGivesBeatThisOwnBeats(t *testing.T) {
	b, err := NewBeatTracker(WithQuiet(true), WithSmallModel())
	if err != nil {
		t.Fatalf("NewBeatTracker: %v", err)
	}
	defer b.Close()
	song, err := b.TrackFile(repoFixture(t, "crates/kjarni/tests/fixtures/drums_120bpm.wav"))
	if err != nil {
		t.Fatalf("TrackFile: %v", err)
	}
	if len(song.Beats) != 24 || song.Duration != 12 {
		t.Fatalf("%d beats over %v s", len(song.Beats), song.Duration)
	}
	for i, beat := range song.Beats {
		if want := float64(26+50*i) / 100; beat != want {
			t.Errorf("beat %d at %v, want %v", i, beat, want)
		}
	}
	if len(song.Downbeats) != len(drumDownbeats) {
		t.Fatalf("downbeats %v", song.Downbeats)
	}
	for i, d := range song.Downbeats {
		if d != drumDownbeats[i] {
			t.Errorf("downbeat %d at %v, want %v", i, d, drumDownbeats[i])
		}
	}
	if math.Abs(song.TempoBPM()-120) > 1e-6 {
		t.Errorf("tempo %v", song.TempoBPM())
	}

	silence := make([]float32, 44100)
	quiet, err := b.Track(silence, 22050)
	if err != nil || len(quiet.Beats) != 0 || quiet.TempoBPM() != 0 {
		t.Errorf("silence: %+v, %v", quiet, err)
	}
	frames, err := b.Frames(silence, 22050)
	if err != nil || len(frames.Beat) != 101 {
		t.Errorf("frames of silence: %v, %v", frames, err)
	}
	if _, err := b.TrackFile("/no/such/file.wav"); err == nil {
		t.Error("a missing file is not an error")
	}
	if _, err := b.Track(silence, 0); err == nil {
		t.Error("a sample rate of 0 is not an error")
	}
}
