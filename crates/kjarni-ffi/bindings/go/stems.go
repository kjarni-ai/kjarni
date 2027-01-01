package kjarni

import (
	"errors"
	"fmt"
	"path/filepath"
	"runtime"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// StemQuality says how thoroughly a song is covered with chunks.
type StemQuality int32

const (
	// StemQualityDefault is the model's own default, medium.
	StemQualityDefault StemQuality = 0
	// StemQualityMedium is one pass, each sample in two chunks.
	StemQualityMedium StemQuality = 1
	// StemQualityHigh is three passes, each sample in two chunks.
	StemQualityHigh StemQuality = 2
	// StemQualityHighest is three passes, each sample in four chunks: twice
	// the time of high.
	StemQualityHighest StemQuality = 3
)

type ffiStemsConfig struct {
	Quality int32
	Quiet   int32
}

type ffiStem struct {
	Name  uintptr
	Left  uintptr
	Right uintptr
	Len   uintptr
}

type ffiStems struct {
	Stems      uintptr
	Count      uintptr
	SampleRate uint32
}

// Stem is one stem of a song: its name and its two channels.
type Stem struct {
	// Name is "vocals", "drums", "bass" or "other".
	Name  string
	Left  []float32
	Right []float32
}

// Stems are the stems of a song, each stereo and as long as the song.
type Stems struct {
	// Stems are vocals, drums, bass and other, in that order.
	Stems []Stem
	// SampleRate is the song's, which the stems keep.
	SampleRate int
}

// Get is the stem called name, or nil.
func (s *Stems) Get(name string) *Stem {
	for i := range s.Stems {
		if s.Stems[i].Name == name {
			return &s.Stems[i]
		}
	}
	return nil
}

// Duration is the song's length in seconds.
func (s *Stems) Duration() float64 {
	if len(s.Stems) == 0 || s.SampleRate == 0 {
		return 0
	}
	return float64(len(s.Stems[0].Left)) / float64(s.SampleRate)
}

// WriteWAVs writes each stem to dir/<name>.wav, 32-bit float stereo,
// creating dir if it is missing, and returns the paths.
func (s *Stems) WriteWAVs(dir string) ([]string, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	if _stemsWriteWavsSym == 0 {
		return nil, errNoStems()
	}
	raw := make([]ffiStem, len(s.Stems))
	keep := make([]func(), 0, len(s.Stems))
	defer func() {
		for _, k := range keep {
			k()
		}
	}()
	paths := make([]string, len(s.Stems))
	for i := range s.Stems {
		st := &s.Stems[i]
		if len(st.Left) != len(st.Right) {
			return nil, fmt.Errorf("stem %s: left and right differ in length", st.Name)
		}
		name, release := cString(st.Name)
		keep = append(keep, release)
		raw[i] = ffiStem{Name: name, Len: uintptr(len(st.Left))}
		if len(st.Left) > 0 {
			raw[i].Left = uintptr(unsafe.Pointer(&st.Left[0]))
			raw[i].Right = uintptr(unsafe.Pointer(&st.Right[0]))
		}
		paths[i] = filepath.Join(dir, st.Name+".wav")
	}
	all := ffiStems{Count: uintptr(len(raw)), SampleRate: uint32(s.SampleRate)}
	if len(raw) > 0 {
		all.Stems = uintptr(unsafe.Pointer(&raw[0]))
	}
	dirPtr, releaseDir := cString(dir)
	defer releaseDir()
	r1, ffiErr := ffiCall(_stemsWriteWavsSym, uintptr(unsafe.Pointer(&all)), dirPtr)
	runtime.KeepAlive(raw)
	runtime.KeepAlive(s)
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return paths, nil
}

// StemSeparator splits songs into vocals, drums, bass and other, with
// Meta's Stem Fission.
type StemSeparator struct {
	handle uintptr
	mu     sync.Mutex
	closed bool
}

func errNoStems() error {
	return errors.New("this Kjarni library has no stem separation; update it")
}

// NewStemSeparator loads Stem Fission, downloading it (1.8 GB) on first use.
// WithQuiet hides download progress.
func NewStemSeparator(quality StemQuality, opts ...Option) (*StemSeparator, error) {
	if err := ensureInit(); err != nil {
		return nil, err
	}
	if _stemsNewSym == 0 {
		return nil, errNoStems()
	}
	if quality < StemQualityDefault || quality > StemQualityHighest {
		return nil, fmt.Errorf("quality must be 0 to 3, not %d", quality)
	}
	o := applyOptions(opts)
	config := ffiStemsConfig{Quality: int32(quality), Quiet: boolToInt(o.quiet)}
	var handle uintptr
	r1, ffiErr := ffiCall(_stemsNewSym, uintptr(unsafe.Pointer(&config)), uintptr(unsafe.Pointer(&handle)))
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return &StemSeparator{handle: handle}, nil
}

type stemsProgressState struct {
	fn         func(done, total int) bool
	panicked   bool
	panicValue any
}

// Stem progress callbacks share one trampoline: purego never releases a
// callback, and allows about two thousand per process.
var (
	stemsProgressOnce sync.Once
	stemsProgressCB   uintptr
	stemsProgressMu   sync.Mutex
	stemsProgressFns  = map[uintptr]*stemsProgressState{}
	stemsProgressNext uintptr
)

func registerStemsProgress(fn func(done, total int) bool) (cb, userData uintptr, state *stemsProgressState, release func()) {
	if fn == nil {
		return 0, 0, nil, func() {}
	}
	stemsProgressOnce.Do(func() {
		stemsProgressCB = purego.NewCallback(func(done, total, userData uintptr) uintptr {
			stemsProgressMu.Lock()
			s := stemsProgressFns[userData]
			stemsProgressMu.Unlock()
			if s == nil || s.panicked {
				return 0
			}
			// A panic cannot unwind through the C frames below; it is kept,
			// the work cancelled, and raised again once the call returns.
			keepGoing := false
			func() {
				defer func() {
					if v := recover(); v != nil {
						s.panicked, s.panicValue = true, v
					}
				}()
				keepGoing = s.fn(int(done), int(total))
			}()
			if keepGoing {
				return 1
			}
			return 0
		})
	})
	state = &stemsProgressState{fn: fn}
	stemsProgressMu.Lock()
	stemsProgressNext++
	id := stemsProgressNext
	stemsProgressFns[id] = state
	stemsProgressMu.Unlock()
	return stemsProgressCB, id, state, func() {
		stemsProgressMu.Lock()
		delete(stemsProgressFns, id)
		stemsProgressMu.Unlock()
	}
}

func takeStems(raw *ffiStems) *Stems {
	defer callWithStruct(_stemsResultFreeSym, unsafe.Pointer(raw), unsafe.Sizeof(*raw))
	out := &Stems{SampleRate: int(raw.SampleRate)}
	if raw.Count == 0 || raw.Stems == 0 {
		return out
	}
	for _, s := range unsafe.Slice((*ffiStem)(unsafe.Pointer(raw.Stems)), int(raw.Count)) {
		out.Stems = append(out.Stems, Stem{
			Name:  goString(s.Name),
			Left:  copyFloats(s.Left, s.Len),
			Right: copyFloats(s.Right, s.Len),
		})
	}
	return out
}

func (s *StemSeparator) lockOpen() error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return errors.New("stem separator is closed")
	}
	return nil
}

func (s *StemSeparator) finish(r1 uintptr, ffiErr error, raw *ffiStems, state *stemsProgressState) (*Stems, error) {
	result := takeStems(raw)
	if state != nil && state.panicked {
		panic(state.panicValue)
	}
	if code := int32(r1); code != 0 {
		return nil, ffiErr
	}
	return result, nil
}

// SeparateFile splits an audio file (WAV, MP3, FLAC, OGG and others).
// progress, if not nil, gets (chunks done, chunks) after each chunk;
// returning false cancels with an error.
func (s *StemSeparator) SeparateFile(path string, progress func(done, total int) bool) (*Stems, error) {
	if err := s.lockOpen(); err != nil {
		return nil, err
	}
	defer s.mu.Unlock()
	pathPtr, keepPath := cString(path)
	defer keepPath()
	cb, userData, state, release := registerStemsProgress(progress)
	defer release()
	var raw ffiStems
	r1, ffiErr := ffiCall(_stemsSeparateFileSym, s.handle, pathPtr, cb, userData, uintptr(unsafe.Pointer(&raw)))
	return s.finish(r1, ffiErr, &raw, state)
}

// Separate splits samples in -1..1 at any sample rate: mono when right is
// nil, otherwise stereo with right as long as left.
func (s *StemSeparator) Separate(left, right []float32, sampleRate int, progress func(done, total int) bool) (*Stems, error) {
	if err := s.lockOpen(); err != nil {
		return nil, err
	}
	defer s.mu.Unlock()
	if sampleRate <= 0 {
		return nil, errors.New("sample rate must be above 0")
	}
	if right != nil && len(right) != len(left) {
		return nil, errors.New("left and right differ in length")
	}
	if len(left) == 0 {
		return nil, errors.New("no samples")
	}
	var rightPtr uintptr
	if right != nil {
		rightPtr = uintptr(unsafe.Pointer(&right[0]))
	}
	cb, userData, state, release := registerStemsProgress(progress)
	defer release()
	var raw ffiStems
	r1, ffiErr := ffiCall(_stemsSeparateAudioSym, s.handle, uintptr(unsafe.Pointer(&left[0])), rightPtr,
		uintptr(len(left)), uintptr(sampleRate), cb, userData, uintptr(unsafe.Pointer(&raw)))
	runtime.KeepAlive(left)
	runtime.KeepAlive(right)
	return s.finish(r1, ffiErr, &raw, state)
}

// Close releases the model. Safe to call more than once.
func (s *StemSeparator) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil
	}
	s.closed = true
	purego.SyscallN(_stemsFreeSym, s.handle)
	s.handle = 0
	return nil
}
