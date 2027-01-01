//go:build integration

package kjarni

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

// basic-pitch 0.4.0's own notes for piano_synth.wav (the Rust tests pin the
// same values from the same reference run).
const (
	pianoNotes     = 13
	pianoC4Start   = 0.104490
	pianoC4End     = 0.998458
	pianoC4Loud    = 0.742878
	pianoC4Bends   = 77
	pianoFrames    = 215
	pianoChordAt   = 43
	pianoSampleHz  = 22050
	pianoSeconds   = 2.5
	pianoTolerance = 1e-4
)

func TestNoteTranscriberGivesTheOfficialNotes(t *testing.T) {
	n, err := NewNoteTranscriber(WithQuiet(true))
	if err != nil {
		t.Fatalf("NewNoteTranscriber: %v", err)
	}
	defer n.Close()
	wav := repoFixture(t, "crates/kjarni/tests/fixtures/piano_synth.wav")
	song, err := n.TranscribeFile(wav)
	if err != nil {
		t.Fatalf("TranscribeFile: %v", err)
	}
	if len(song.Notes) != pianoNotes || math.Abs(song.Duration-pianoSeconds) > 1e-6 {
		t.Fatalf("%d notes over %v s", len(song.Notes), song.Duration)
	}
	c4 := song.Notes[1]
	if c4.Pitch != 60 || c4.Name() != "C4" || math.Abs(c4.Start-pianoC4Start) > pianoTolerance ||
		math.Abs(c4.End-pianoC4End) > pianoTolerance || math.Abs(float64(c4.Amplitude)-pianoC4Loud) > 1e-3 ||
		len(c4.Bends) != pianoC4Bends {
		t.Errorf("C4 is %+v", c4)
	}

	mid := filepath.Join(t.TempDir(), "piano.mid")
	if err := song.WriteMidi(mid); err != nil {
		t.Fatalf("WriteMidi: %v", err)
	}
	if b, err := os.ReadFile(mid); err != nil || len(b) < 100 || string(b[:4]) != "MThd" {
		t.Errorf("MIDI file: %d bytes, %v", len(b), err)
	}

	quiet, err := n.Transcribe(make([]float32, pianoSampleHz), pianoSampleHz)
	if err != nil || len(quiet.Notes) != 0 {
		t.Errorf("silence: %v, %v", quiet, err)
	}
	if _, err := n.TranscribeFile("/no/such/file.wav"); err == nil {
		t.Error("a missing file is not an error")
	}
	if _, err := NewNoteTranscriber(WithQuiet(true), WithOnsetThreshold(2)); err == nil {
		t.Error("a threshold above 1 is not an error")
	}
}

func TestNoteFramesAndAStream(t *testing.T) {
	n, err := NewNoteTranscriber(WithQuiet(true))
	if err != nil {
		t.Fatalf("NewNoteTranscriber: %v", err)
	}
	f, err := n.FramesFile(repoFixture(t, "crates/kjarni/tests/fixtures/piano_synth.wav"))
	if err != nil {
		t.Fatalf("FramesFile: %v", err)
	}
	if f.Frames != pianoFrames || len(f.Contour) != pianoFrames*NoteContourBins {
		t.Fatalf("%d frames, %d contour values", f.Frames, len(f.Contour))
	}
	var held []int
	for p := 21; p <= 108; p++ {
		if f.Sounding(pianoChordAt, p) > 0.5 {
			held = append(held, p)
		}
	}
	if len(held) != 3 || held[0] != 60 || held[1] != 64 || held[2] != 67 {
		t.Errorf("sounding half a second in: %v", held)
	}

	s, err := n.Stream(pianoSampleHz)
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	defer s.Close()
	n.Close()
	audio := make([]float32, pianoSampleHz)
	for i := range audio {
		audio[i] = float32(math.Sin(float64(i)*0.0627) * 0.3)
	}
	next := 0
	for at := 0; at < len(audio); at += 2000 {
		end := min(at+2000, len(audio))
		got, err := s.Push(audio[at:end])
		if err != nil {
			t.Fatalf("Push: %v", err)
		}
		if got.Frames > 0 {
			if got.FirstFrame != next {
				t.Fatalf("frames from %d, want %d", got.FirstFrame, next)
			}
			next += got.Frames
		}
	}
	if next <= 60 {
		t.Errorf("%d frames from a second", next)
	}
}
