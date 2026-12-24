package server

import (
	"net/http"
	"log/slog"

	"github.com/gin-gonic/gin"
)

type StopRequest struct {
	JobID string `json:"job_id"`
	sched *Scheduler
}

func (s *Server) StopModelHandler(c *gin.Context) {
	var req StopRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "Invalid request body"})
		return
	}

	if req.JobID != "" {
		cancelStreamJobByID(req.JobID)
		slog.Info("Successfully stopped Model/Job with Job_ID: ", req.JobID)
		c.JSON(http.StatusOK, gin.H{
			"status": "stopped",
			"job_id": req.JobID,
			"message": "Model/JobID was stopped Successfully",
		})
		return
	}

	// Return informative status
	slog.Info("Failed to stop model/job: No JobID Provided!")
	c.JSON(http.StatusOK, gin.H{
		"status": "failure",
		"job_id": "Null",
		"message": "No Job ID Was Provided, No models were stopped!",
	})
}

func StopAllModelHandler() int {
	slog.Info("Attempted an full halt of all JobID runs")
	defaultStreamJobs.mu.Lock()
	active := make([]*streamJob, 0, len(defaultStreamJobs.jobs))
	for _, job := range defaultStreamJobs.jobs {
		if !job.done {
			active = append(active, job)
		}
	}
	defaultStreamJobs.mu.Unlock()

	for _, job := range active {
		if job.cancel != nil {
			job.cancel()
		}
		job.finish(nil)
	}

	slog.Info("Successfully completed a full halt of all JobIDs")
	return len(active)
}