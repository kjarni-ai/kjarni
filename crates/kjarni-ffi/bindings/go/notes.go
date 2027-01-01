package kjarni

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type ffiNotesConfig struct {
	OnsetThreshold float32
	FrameThreshold float32
	MinNoteMs      float32
	MinFrequency   float32
	MaxFrequency   float32
	Melodia        int32
	Quiet          int32
}

type ffiNote struct {
	Start     float64
	End       float64
	Pitch     uint32
	Amplitude float32
	Bends     uintptr
	BendsLen  uintptr
}

type ffiNoteTranscription struct {
	Notes        uintptr
	Len          uintptr
	DurationSecs float64
}

type ffiNoteFrames struct {
	Note       uintptr
	Onset      uintptr
	Contour    uintptr
	Frames     uintptr
	FirstFrame uintptr
}

// NoteKeys is the keys in a row of NoteFrames.Note and Onset, from MIDI 21.
const NoteKeys = 88

// NoteContourBins is the bins in a row of NoteFrames.Contour, three a
// semitone from MIDI 21.
const NoteContourBins = 264

var noteNames = [12]string{"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"}

// Note is one note.
type Note struct {
	// Start and End are seconds from the start of the recording.
	Start, End float64
	// Pitch is the MIDI note number, 21 (A0) to 108 (C8).
	Pitch int
	// Amplitude is 0 to 1; as a MIDI velocity, round(127 * Amplitude).
	Amplitude float32
	// Bends has one per frame of the note, in thirds of a semitone from Pitch.
	Bends []int32
}

// Name is the note's name, such as "C4" for MIDI 60.
func (n Note) Name() string {
	return fmt.Sprintf("%s%d", noteNames[n.Pitch%12], n.Pitch/12-1)
}

// NoteTranscription is the notes in a recording.
type NoteTranscription struct {
	// Notes are by start time, then pitch.
	Notes []Note
	// Duration is the recording's length in seconds.
	Duration float64
}

// WriteMidi writes the notes as a standard MIDI file, as basic-pitch writes
// one: 120 bpm, Electric Piano 1, pitch bends on notes that overlap no other.
func (t *NoteTranscription) WriteMidi(path string) error {
	if err := ensureInit(); err != nil {
		return err
	}
	if _noteWriteMidiSym == 0 {
		return errNoNotes()
	}
	raw := make([]ffiNote, len(t.Notes))
	for i, n := range t.Notes {
		raw[i] = ffiNote{Start: n.Start, End: n.End, Pitch: uint32(n.Pitch), Amplitude: n.Amplitude,
			BendsLen: uintptr(len(n.Bends))}
		if len(n.Bends) > 0 {
			raw[i].Bends = uintptr(unsafe.Pointer(&n.Bends[0]))
		}
	}
	native := ffiNoteTranscription{Len: uintptr(len(raw)), DurationSecs: t.Duration}
	if len(raw) > 0 {
		native.Notes = uintptr(unsafe.Pointer(&raw[0]))
	}
	pathPtr, keepPath := cString(path)
	defer keepPath()
	r1, ffiErr := ffiCall(_noteWriteMidiSym, uintptr(unsafe.Pointer(&native)), pathPtr)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(t)
	if code := int32(r1); code != 0 {
		return ffiErr
	}
	return nil
}

// NoteFrames are frames of note activity, onsets and pitch contour: one every
// 256 samples at 22,050 Hz (about 11.6 ms).
type NoteFrames struct {
	// Note is Frames*88, row by row: the probability each key is sounding.
	Note []float32
	// Onset is Frames*88: the probability each key starts sounding.
	Onset []float32
	// Contour is Frames*264: pitch salience.
	Contour []float32
	Frames  int
	// FirstFrame is the index of the first frame from the start of the stream
	// (0 for a recording).
	FirstFrame int
}

// Sounding is the probability that MIDI note pitch is sounding in frame.
func (f *NoteFrames) Sounding(frame, pitch int) float32 {
	return f.Note[frame*NoteKeys+pitch-21]
}

// NoteTranscriber finds which notes are played in a recording (piano,
// guitar, voice...), with Basic Pitch (155 KB, CPU), as Spotify's
// basic-pitch finds them.
type NoteTranscriber struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

func errNoNotes() error {
	return errors.New("this Kjarni library has no note transcription; update it")
}

// NewNoteTranscriber loads Basic Pitch, downloading it (155 KB) on first use.
// WithOnsetThreshold, WithFrameThreshold, WithMinNote, WithFrequencyRange and
// WithoutMelodia change basic-pitch's defaults; WithQuiet hides download
// progress.
func NewNoteTranscriber(opts ...Option) (*NoteTranscriber, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	if _notesNewSym == 0 {
		return nil, errNoNotes()
	}
	o := applyOptions(opts)
	config := ffiNotesConfig{
		OnsetThreshold: 0.5,
		FrameThreshold: 0.3,
		MinNoteMs:      127.7,
		Melodia:        1,
		Quiet:          boolToInt(o.quiet),
	}
	if o.onsetThreshold != nil {
		config.OnsetThreshold = *o.onsetThreshold
	}
	if o.frameThreshold != nil {
		config.FrameThreshold = *o.frameThreshold
	}
	if o.minNoteMs != nil {
		config.MinNoteMs = *o.minNoteMs
	}
	if o.minFrequency < 0 || o.maxFrequency < 0 {
		return nil, errors.New("frequencies must be above 0")
	}
	config.MinFrequency = o.minFrequency
	config.MaxFrequency = o.maxFrequency
	if o.noMelodia {
		config.Melodia = 0
	}
	var handle uintptr
	r1, ffiErr := ffiCall(_notesNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &NoteTranscriber{handle: handle}, nil
}

func takeNoteTranscription(raw *ffiNoteTranscription) *NoteTranscription {
	defer callWithStruct(_noteTranscriptionFreeSym, unsafe.Pointer(raw), unsafe.Sizeof(*raw))
	t := &NoteTranscription{Notes: make([]Note, int(raw.Len)), Duration: raw.DurationSecs}
	if raw.Len == 0 || raw.Notes == 0 {
		return t
	}
	for i, n := range unsafe.Slice((*ffiNote)(unsafe.Pointer(raw.Notes)), int(raw.Len)) {
		bends := make([]int32, int(n.BendsLen))
		if n.BendsLen > 0 && n.Bends != 0 {
			copy(bends, unsafe.Slice((*int32)(unsafe.Pointer(n.Bends)), int(n.BendsLen)))
		}
		t.Notes[i] = Note{Start: n.Start, End: n.End, Pitch: int(n.Pitch), Amplitude: n.Amplitude, Bends: bends}
	}
	return t
}

func takeNoteFrames(raw *ffiNoteFrames) *NoteFrames {
	defer callWithStruct(_noteFramesFreeSym, unsafe.Pointer(raw), unsafe.Sizeof(*raw))
	n := int(raw.Frames)
	return &NoteFrames{
		Note:       copyFloats(raw.Note, uintptr(n*NoteKeys)),
		Onset:      copyFloats(raw.Onset, uintptr(n*NoteKeys)),
		Contour:    copyFloats(raw.Contour, uintptr(n*NoteContourBins)),
		Frames:     n,
		FirstFrame: int(raw.FirstFrame),
	}
}

func (n *NoteTranscriber) lockOpen() error {
	n.mu.Lock()
	if n.closed {
		n.mu.Unlock()
		return errors.New("note transcriber is closed")
	}
	return nil
}

func samplesPtr(samples []float32) uintptr {
	if len(samples) == 0 {
		return 0
	}
	return uintptr(unsafe.Pointer(&samples[0]))
}

// TranscribeFile finds the notes in an audio file (WAV, MP3, FLAC, OGG and
// others).
func (n *NoteTranscriber) TranscribeFile(path string) (*NoteTranscription, error) {
	if err := n.lockOpen(); err != nil {
		return nil, err
	}
	defer n.mu.Unlock()
	pathPtr, keepPath := cString(path)
	defer keepPath()
	var raw ffiNoteTranscription
	r1, ffiErr := ffiCall(_notesTranscribeFileSym, n.handle, pathPtr, uintptr(unsafe.Pointer(&raw)))
	result := takeNoteTranscription(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Transcribe finds the notes in mono samples in -1..1 at any sample rate.
func (n *NoteTranscriber) Transcribe(samples []float32, sampleRate int) (*NoteTranscription, error) {
	if err := n.lockOpen(); err != nil {
		return nil, err
	}
	defer n.mu.Unlock()
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var raw ffiNoteTranscription
	r1, ffiErr := ffiCall(_notesTranscribeAudioSym, n.handle, samplesPtr(samples), uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	result := takeNoteTranscription(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// FramesFile gives the raw frames of an audio file.
func (n *NoteTranscriber) FramesFile(path string) (*NoteFrames, error) {
	if err := n.lockOpen(); err != nil {
		return nil, err
	}
	defer n.mu.Unlock()
	pathPtr, keepPath := cString(path)
	defer keepPath()
	var raw ffiNoteFrames
	r1, ffiErr := ffiCall(_notesFramesFileSym, n.handle, pathPtr, uintptr(unsafe.Pointer(&raw)))
	result := takeNoteFrames(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Frames gives the raw frames of mono samples at any sample rate.
func (n *NoteTranscriber) Frames(samples []float32, sampleRate int) (*NoteFrames, error) {
	if err := n.lockOpen(); err != nil {
		return nil, err
	}
	defer n.mu.Unlock()
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var raw ffiNoteFrames
	r1, ffiErr := ffiCall(_notesFramesAudioSym, n.handle, samplesPtr(samples), uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	result := takeNoteFrames(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Stream starts note frames over a live stream of mono audio at sampleRate.
// The stream outlives the transcriber; close it when done.
func (n *NoteTranscriber) Stream(sampleRate int) (*NoteStream, error) {
	if err := n.lockOpen(); err != nil {
		return nil, err
	}
	defer n.mu.Unlock()
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var handle uintptr
	r1, ffiErr := ffiCall(_notesStreamNewSym, n.handle, uintptr(sampleRate), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &NoteStream{handle: handle}, nil
}

// Close releases the model. Streams made from it keep working. Safe to call
// more than once.
func (n *NoteTranscriber) Close() error {
	n.mu.Lock()
	defer n.mu.Unlock()
	if n.closed {
		return nil
	}
	n.closed = true
	purego.SyscallN(_notesFreeSym, n.handle)
	n.handle = 0
	return nil
}

// NoteStream gives note frames over a live stream: push samples as they
// arrive, in any amounts. Each frame comes about 116 ms after its audio.
type NoteStream struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

// Push gives the frames these samples make ready, often none.
func (s *NoteStream) Push(samples []float32) (*NoteFrames, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, errors.New("note stream is closed")
	}
	var raw ffiNoteFrames
	r1, ffiErr := ffiCall(_notesStreamPushSym, s.handle, samplesPtr(samples), uintptr(len(samples)),
		uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	result := takeNoteFrames(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Close releases the stream. Safe to call more than once.
func (s *NoteStream) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	purego.SyscallN(_notesStreamFreeSym, s.handle)
	s.handle = 0
	return nil
}
