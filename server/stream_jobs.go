package server

import (
	"context"
	"encoding/json"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/gin-gonic/gin"
)

const streamJobTTL = 10 * time.Minute

type streamJob struct {
	mu         sync.Mutex
	buf        []byte
	done       bool
	errMsg     string
	finishedAt time.Time
	cancel     context.CancelFunc
	notify     chan struct{}
}

type streamJobStore struct {
	mu   sync.RWMutex
	jobs map[string]*streamJob
}

var defaultStreamJobs = newStreamJobStore()

func newStreamJobStore() *streamJobStore {
	s := &streamJobStore{
		jobs: make(map[string]*streamJob),
	}
	go s.sweepExpired()
	return s
}

func (s *streamJobStore) sweepExpired() {
	ticker := time.NewTicker(time.Minute)
	defer ticker.Stop()

	for now := range ticker.C {
		s.mu.Lock()
		for id, job := range s.jobs {
			job.mu.Lock()
			expired := job.done && !job.finishedAt.IsZero() && now.Sub(job.finishedAt) > streamJobTTL
			job.mu.Unlock()
			if expired {
				delete(s.jobs, id)
			}
		}
		s.mu.Unlock()
	}
}

func (s *streamJobStore) create(id string, cancel context.CancelFunc) *streamJob {
	job := &streamJob{
		cancel: cancel,
		notify: make(chan struct{}),
	}
	s.mu.Lock()
	s.jobs[id] = job
	s.mu.Unlock()
	return job
}

func (s *streamJobStore) get(id string) (*streamJob, bool) {
	s.mu.RLock()
	job, ok := s.jobs[id]
	s.mu.RUnlock()
	return job, ok
}

func (j *streamJob) signal() {
	close(j.notify)
	j.notify = make(chan struct{})
}

func (j *streamJob) append(p []byte) {
	if len(p) == 0 {
		return
	}
	j.mu.Lock()
	j.buf = append(j.buf, p...)
	j.signal()
	j.mu.Unlock()
}

func (j *streamJob) finish(err error) {
	j.mu.Lock()
	if !j.done {
		j.done = true
		j.finishedAt = time.Now()
		if err != nil {
			j.errMsg = err.Error()
		}
		j.signal()
	}
	j.mu.Unlock()
}

// sliceFrom returns complete UTF-8 bytes starting at byte offset so multi-byte
// characters are never split across poll responses.
func (j *streamJob) sliceFrom(offset int) (data string, nextOffset int, done bool, errMsg string) {
	j.mu.Lock()
	defer j.mu.Unlock()

	if offset < 0 {
		offset = 0
	}
	if offset > len(j.buf) {
		offset = len(j.buf)
	}

	raw := j.buf[offset:]
	validLen := len(raw)
	if !j.done {
		for validLen > 0 && !utf8.Valid(raw[:validLen]) {
			validLen--
		}
	}

	data = string(raw[:validLen])
	nextOffset = offset + validLen
	return data, nextOffset, j.done, j.errMsg
}

// ginBufferingWriter embeds gin.ResponseWriter so handlers calling c.Writer.Write,
// WriteString, Flush, or Status keep working while teeing bytes into streamJob and
// absorbing client socket disconnects without aborting upstream llama.cpp generation.
type ginBufferingWriter struct {
	gin.ResponseWriter
	job    *streamJob
	broken bool
	code   int
}

func (b *ginBufferingWriter) WriteHeader(statusCode int) {
	b.code = statusCode
	if !b.broken {
		b.ResponseWriter.WriteHeader(statusCode)
	}
}

func (b *ginBufferingWriter) WriteHeaderNow() {
	if !b.broken {
		b.ResponseWriter.WriteHeaderNow()
	}
}

func (b *ginBufferingWriter) Status() int {
	if b.code != 0 {
		return b.code
	}
	return b.ResponseWriter.Status()
}

func (b *ginBufferingWriter) Write(p []byte) (int, error) {
	b.job.append(p)
	if !b.broken {
		if _, err := b.ResponseWriter.Write(p); err != nil {
			b.broken = true
		}
	}
	return len(p), nil
}

func (b *ginBufferingWriter) WriteString(s string) (int, error) {
	return b.Write([]byte(s))
}

func (b *ginBufferingWriter) Flush() {
	if !b.broken {
		b.ResponseWriter.Flush()
	}
}

// detachedChatMiddleware wraps a Gin /api/chat route. When X-Job-Id is present,
// c.Request is swapped to a detached context and c.Writer tees bytes to defaultStreamJobs.
func (w *ginBufferingWriter) CloseNotify() <-chan bool {
	return nil
}

func detachedChatMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		jobID := strings.TrimSpace(c.GetHeader("X-Job-Id"))
		if jobID == "" {
			c.Next()
			return
		}

		detachedCtx, cancel := context.WithCancel(context.Background())
		job := defaultStreamJobs.create(jobID, cancel)

		origReq := c.Request
		origWriter := c.Writer
		bw := &ginBufferingWriter{
			ResponseWriter: origWriter,
			job:            job,
		}

		c.Request = origReq.Clone(detachedCtx)
		c.Writer = bw

		defer func() {
			c.Request = origReq
			c.Writer = origWriter

			var jobErr error
			if bw.Status() >= 400 {
				jobErr = http.ErrAbortHandler
			} else if len(c.Errors) > 0 {
				jobErr = c.Errors.Last().Err
			}
			job.finish(jobErr)
		}()

		c.Next()
	}
}

// handleStreamJobGin serves GET /api/job/:id?offset=<byte_offset> for resume polling.
func handleStreamJobGin(c *gin.Context) {
	jobID := strings.TrimSpace(c.Param("id"))
	job, ok := defaultStreamJobs.get(jobID)
	if !ok {
		c.JSON(http.StatusNotFound, gin.H{"error": "job not found"})
		return
	}

	offset, _ := strconv.Atoi(c.Query("offset"))
	data, nextOffset, done, errMsg := job.sliceFrom(offset)

	var errPtr *string
	if errMsg != "" {
		errPtr = &errMsg
	}

	c.Header("Cache-Control", "no-store")
	c.JSON(http.StatusOK, gin.H{
		"data":       data,
		"nextOffset": nextOffset,
		"done":       done,
		"error":      errPtr,
	})
}

// cancelStreamJobByID cancels an active detached job if present; call this from
// an existing POST /api/stop handler if one is already registered.
func cancelStreamJobByID(jobID string) bool {
	jobID = strings.TrimSpace(jobID)
	if jobID == "" {
		return false
	}
	if job, ok := defaultStreamJobs.get(jobID); ok {
		job.cancel()
		job.finish(nil)
		return true
	}
	return false
}

// handleStopStreamJobGin serves POST /api/stop with {"job_id": "..."}.
func handleStopStreamJobGin(c *gin.Context) {
	var body struct {
		JobID string `json:"job_id"`
	}
	if err := json.NewDecoder(c.Request.Body).Decode(&body); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid json"})
		return
	}

	cancelStreamJobByID(body.JobID)
	c.JSON(http.StatusOK, gin.H{"stopped": true})
}
