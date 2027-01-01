package kjarni

import (
	"errors"
	"runtime"
	"sort"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

type ffiBeatsConfig struct {
	Small int32
	Quiet int32
}

type ffiBeatTrack struct {
	Beats        uintptr
	BeatsLen     uintptr
	Downbeats    uintptr
	DownbeatsLen uintptr
	DurationSecs float64
}

type ffiBeatFrames struct {
	Beat     uintptr
	Downbeat uintptr
	Len      uintptr
}

// BeatTrack is the beats and bar starts of a recording.
type BeatTrack struct {
	// Beats are beat times in seconds, in order.
	Beats []float64
	// Downbeats are the first beat of each bar, in seconds; each is also a beat.
	Downbeats []float64
	// Duration is the recording's length in seconds.
	Duration float64
}

// TempoBPM is beats a minute, from the median gap between beats; 0 with
// fewer than two beats.
func (t *BeatTrack) TempoBPM() float64 {
	if len(t.Beats) < 2 {
		return 0
	}
	gaps := make([]float64, 0, len(t.Beats)-1)
	for i := 1; i < len(t.Beats); i++ {
		gaps = append(gaps, t.Beats[i]-t.Beats[i-1])
	}
	sort.Float64s(gaps)
	mid := len(gaps) / 2
	median := gaps[mid]
	if len(gaps)%2 == 0 {
		median = (gaps[mid-1] + gaps[mid]) / 2
	}
	return 60 / median
}

// BeatFrames are a beat and a downbeat logit for every 20 ms frame: above 0
// is likelier than not.
type BeatFrames struct {
	Beat     []float32
	Downbeat []float32
}

// BeatTracker finds where the beats and bar starts are in a recording of
// music, with Beat This!.
type BeatTracker struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

func errNoBeats() error {
	return errors.New("this Kjarni library has no beat tracking; update it")
}

// NewBeatTracker loads Beat This!, downloading it on first use: the full
// model (78 MB), or with WithSmallModel the small one (8 MB). WithQuiet
// hides download progress.
func NewBeatTracker(opts ...Option) (*BeatTracker, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	if _beatsNewSym == 0 {
		return nil, errNoBeats()
	}
	o := applyOptions(opts)
	config := ffiBeatsConfig{Small: boolToInt(o.smallModel), Quiet: boolToInt(o.quiet)}
	var handle uintptr
	r1, ffiErr := ffiCall(_beatsNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &BeatTracker{handle: handle}, nil
}

func copyDoubles(p, n uintptr) []float64 {
	out := make([]float64, int(n))
	if n > 0 && p != 0 {
		copy(out, unsafe.Slice((*float64)(unsafe.Pointer(p)), int(n)))
	}
	return out
}

func takeBeatTrack(raw *ffiBeatTrack) *BeatTrack {
	defer callWithStruct(_beatTrackFreeSym, unsafe.Pointer(raw), unsafe.Sizeof(*raw))
	return &BeatTrack{
		Beats:     copyDoubles(raw.Beats, raw.BeatsLen),
		Downbeats: copyDoubles(raw.Downbeats, raw.DownbeatsLen),
		Duration:  raw.DurationSecs,
	}
}

func (b *BeatTracker) lockOpen() error {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return errors.New("beat tracker is closed")
	}
	return nil
}

// TrackFile finds the beats of an audio file (WAV, MP3, FLAC, OGG and
// others).
func (b *BeatTracker) TrackFile(path string) (*BeatTrack, error) {
	if err := b.lockOpen(); err != nil {
		return nil, err
	}
	defer b.mu.Unlock()
	pathPtr, keepPath := cString(path)
	defer keepPath()
	var raw ffiBeatTrack
	r1, ffiErr := ffiCall(_beatsTrackFileSym, b.handle, pathPtr, uintptr(unsafe.Pointer(&raw)))
	result := takeBeatTrack(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Track finds the beats of mono samples in -1..1 at any sample rate.
func (b *BeatTracker) Track(samples []float32, sampleRate int) (*BeatTrack, error) {
	if err := b.lockOpen(); err != nil {
		return nil, err
	}
	defer b.mu.Unlock()
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	var raw ffiBeatTrack
	r1, ffiErr := ffiCall(_beatsTrackAudioSym, b.handle, data, uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	result := takeBeatTrack(&raw)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// Frames gives the beat and downbeat logits of mono samples at any sample
// rate.
func (b *BeatTracker) Frames(samples []float32, sampleRate int) (*BeatFrames, error) {
	if err := b.lockOpen(); err != nil {
		return nil, err
	}
	defer b.mu.Unlock()
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	var data uintptr
	if len(samples) > 0 {
		data = uintptr(unsafe.Pointer(&samples[0]))
	}
	var raw ffiBeatFrames
	r1, ffiErr := ffiCall(_beatsFramesAudioSym, b.handle, data, uintptr(len(samples)),
		uintptr(sampleRate), uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(samples)
	defer callWithStruct(_beatFramesFreeSym, unsafe.Pointer(&raw), unsafe.Sizeof(raw))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &BeatFrames{Beat: copyFloats(raw.Beat, raw.Len), Downbeat: copyFloats(raw.Downbeat, raw.Len)}, nil
}

// Close releases the model. Safe to call more than once.
func (b *BeatTracker) Close() error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return nil
	}
	b.closed = true
	purego.SyscallN(_beatsFreeSym, b.handle)
	b.handle = 0
	return nil
}
