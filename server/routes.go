package server

import (
	"cmp"
	"context"
	"crypto/tls"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"log/slog"
	"math"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"
	"time"
	"path/filepath"
	"strconv"

	"github.com/gin-contrib/cors"
	"github.com/gin-gonic/gin"

	"github.com/EnlistedGhost/Yollama/api"
	"github.com/EnlistedGhost/Yollama/auth"
	"github.com/EnlistedGhost/Yollama/discover"
	"github.com/EnlistedGhost/Yollama/envconfig"
	"github.com/EnlistedGhost/Yollama/format"
	"github.com/EnlistedGhost/Yollama/fs/ggml"
	"github.com/EnlistedGhost/Yollama/llm"
	"github.com/EnlistedGhost/Yollama/logutil"
	"github.com/EnlistedGhost/Yollama/manifest"
	"github.com/EnlistedGhost/Yollama/types/errtypes"
	"github.com/EnlistedGhost/Yollama/types/model"
	"github.com/EnlistedGhost/Yollama/version"
)

func writeModelRefParseError(c *gin.Context, err error, fallbackStatus int, fallbackMessage string) {
	switch {
	case errors.Is(err, errConflictingModelSource):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	case errors.Is(err, model.ErrUnqualifiedName):
		c.JSON(http.StatusBadRequest, gin.H{"error": errtypes.InvalidModelNameErrMsg})
	default:
		c.JSON(fallbackStatus, gin.H{"error": fallbackMessage})
	}
}

// Set to either release or debug if development iteration
var mode string = gin.ReleaseMode
var ModelLoadedNum int = 0

type Server struct {
	addr          net.Addr
	sched         *Scheduler
	defaultNumCtx int
	requestLogger *inferenceRequestLogger
	modelCaches   *modelCaches
}

// Set to either release or debug if development iteration (default)
func init() {
	switch mode {
	//case gin.DebugMode:
	case gin.ReleaseMode:
	//case gin.TestMode:
	default:
		mode = gin.ReleaseMode
	}

	gin.SetMode(mode)
}

var (
	errRequired    = errors.New("is required")
	errBadTemplate = errors.New("template error")
)

func (s *Server) modelOptions(model *Model, requestOpts map[string]any, applyModelBatchDefault bool) (api.Options, error) {
	return s.applyModelOptions(model, requestOpts, applyBatchDefault(model, requestOpts))
}

func (s *Server) applyModelOptions(model *Model, requestOpts map[string]any, applyModelBatchDefault bool) (api.Options, error) {
	opts := api.DefaultOptions()
	if opts.NumCtx == 0 {
		opts.NumCtx = s.defaultNumCtx
	}

	// api.Options stores defaulted values
	err_apiOpts := opts.FromMap(model.Options)
	if err_apiOpts != nil {
		return api.Options{}, err_apiOpts
	}

	err_reqOpts := opts.FromMap(requestOpts)
	if err_reqOpts != nil {
		return api.Options{}, err_reqOpts
	}

	if applyModelBatchDefault {
		opts = llm.WithDefaultModelNumBatch(opts)
	}

	return opts, nil
}

func applyBatchDefault(m *Model, requestOpts map[string]any) bool {
	if m == nil || hasOption(m.Options, "num_batch") || hasOption(requestOpts, "num_batch") {
		return false
	}
	if slices.Contains(m.Config.Capabilities, string(model.CapabilityEmbedding)) {
		return true
	}
	return m.ModelPath != "" && m.CheckCapabilities(model.CapabilityEmbedding) == nil
}

func hasOption(opts map[string]any, name string) bool {
	_, ok := opts[name]
	return ok
}

func usesAutomaticNumCtx(model *Model, requestOpts map[string]any) bool {
	if _, ok := requestOpts["num_ctx"]; ok {
		return false
	}
	if model != nil {
		if _, ok := model.Options["num_ctx"]; ok {
			return false
		}
	}
	return true
}

func usesAutomaticNumBatch(model *Model, requestOpts map[string]any) bool {
	if _, ok := requestOpts["num_batch"]; ok {
		return false
	}
	if model != nil {
		if _, ok := model.Options["num_batch"]; ok {
			return false
		}
	}
	return true
}

// Schedules runner after validating inputs, capabilities, and options
// Returns allocated runner, model instance, and consolidated options (or) error
func (s *Server) scheduleRunner(ctx context.Context, model *Model, capable []model.Capability, requestOpts map[string]any, keepAlive *api.Duration) (llm.LlamaServer, *Model, *api.Options, error) {
	if model == nil || model.Name == "" {
		return nil, nil, nil, fmt.Errorf("model %w", errRequired)
	}

	err := model.CheckCapabilities(capable...)
	if err != nil {
		return nil, nil, nil, fmt.Errorf("%s %w", model.Name, err)
	}

	numCtxAuto := usesAutomaticNumCtx(model, requestOpts)
	modelBatchDefault := applyBatchDefault(model, requestOpts)
	numBatchAuto := usesAutomaticNumBatch(model, requestOpts) && !modelBatchDefault
	opts, err := s.modelOptions(model, requestOpts, modelBatchDefault)
	if err != nil {
		return nil, nil, nil, err
	}

	runnerCh, errCh := s.sched.getRunner(ctx, model, opts, keepAlive, numCtxAuto, numBatchAuto)
	var runner *runnerRef
	select {
	case runner = <-runnerCh:
	case err = <-errCh:
		return nil, nil, nil, err
	}

	return runner.llama, model, &opts, nil
}

func signinURL() (string, error) {
	pubKey, err := auth.GetPublicKey()
	if err != nil {
		return "", err
	}

	encKey := base64.RawURLEncoding.EncodeToString([]byte(pubKey))
	h, _ := os.Hostname()
	return fmt.Sprintf("signinURLStr", url.PathEscape(h), encKey), nil
}

func normalize(vec []float32) ([]float32, error) {
	var sum float32
	for _, v := range vec {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, errors.New("embedding contains NaN or Inf values")
		}
		sum += v * v
	}

	norm := float32(1.0 / max(math.Sqrt(float64(sum)), 1e-12))
	for i := range vec {
		vec[i] *= norm
	}
	return vec, nil
}

func (s *Server) PullHandler(c *gin.Context) {
	var req api.PullRequest
	err := c.ShouldBindJSON(&req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	modelRef, err := parseNormalizePullModelRef(cmp.Or(req.Model, req.Name))
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, errtypes.InvalidModelNameErrMsg)
		return
	}

	name := modelRef.Name

	name, err = getExistingName(name)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	ch := make(chan any)
	go func() {
		defer close(ch)
		fn := func(r api.ProgressResponse) {
			ch <- r
		}

		regOpts := &registryOptions{
			Insecure: req.Insecure,
		}

		ctx, cancel := context.WithCancel(c.Request.Context())
		defer cancel()

		if err := PullModel(ctx, name.DisplayShortest(), regOpts, fn); err != nil {
			ch <- gin.H{"error": err.Error()}
			return
		}
	}()

	if req.Stream != nil && !*req.Stream {
		waitForStream(c, ch)
		return
	}

	streamResponse(c, ch)
}

// getExistingName searches the models directory for the longest prefix match of
// the input name and returns the input name with all existing parts replaced
// with each part found. If no parts are found, the input name is returned as
// is.
func getExistingName(n model.Name) (model.Name, error) {
	var zero model.Name
	existing, err := manifest.Manifests(true)
	if err != nil {
		return zero, err
	}
	var set model.Name // tracks parts already canonicalized
	for e := range existing {
		if set.Host == "" && strings.EqualFold(e.Host, n.Host) {
			n.Host = e.Host
		}
		if set.Namespace == "" && strings.EqualFold(e.Namespace, n.Namespace) {
			n.Namespace = e.Namespace
		}
		if set.Model == "" && strings.EqualFold(e.Model, n.Model) {
			n.Model = e.Model
		}
		if set.Tag == "" && strings.EqualFold(e.Tag, n.Tag) {
			n.Tag = e.Tag
		}
	}

	return n, nil
}

func (s *Server) DeleteHandler(c *gin.Context) {
	var r api.DeleteRequest
	if err := c.ShouldBindJSON(&r); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	modelRef, err := parseNormalizePullModelRef(cmp.Or(r.Model, r.Name))
	if err != nil {
		switch {
		case errors.Is(err, errConflictingModelSource):
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		case errors.Is(err, model.ErrUnqualifiedName):
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("name %q is invalid", cmp.Or(r.Model, r.Name))})
		default:
			c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		}
		return
	}

	n, err := getExistingName(modelRef.Name)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", cmp.Or(r.Model, r.Name))})
		return
	}

	m, err := manifest.ParseNamedManifest(n)
	if err != nil {
		switch {
		case os.IsNotExist(err):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", cmp.Or(r.Model, r.Name))})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if err := m.Remove(); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	removed, err := m.RemoveLayers()
	removeGGUFMetadata(removed...)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
}

func (s *Server) ShowHandler(c *gin.Context) {
	var req api.ShowRequest
	err := c.ShouldBindJSON(&req)
	switch {
	case errors.Is(err, io.EOF):
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	case err != nil:
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if req.Model != "" {
		// noop
	} else if req.Name != "" {
		req.Model = req.Name
	} else {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, err.Error())
		return
	}

	name := modelRef.Name
	name, err = getExistingName(name)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	req.Model = name.DisplayShortest()

	var resp *api.ShowResponse
	if modelShowCacheable(req) && s.modelCaches != nil && s.modelCaches.show != nil {
		resp, err = s.modelCaches.show.GetLocal(req)
	} else {
		resp, err = GetModelInfo(req)
	}
	if err != nil {
		var statusErr api.StatusError
		switch {
		case os.IsNotExist(err):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case errors.As(err, &statusErr):
			c.JSON(statusErr.StatusCode, gin.H{"error": statusErr.ErrorMessage})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	if modelRef.Source == modelSourceLocal {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", modelRef.Original)})
		return
	}

	c.JSON(http.StatusOK, resp)
}

func GetModelInfo(req api.ShowRequest) (*api.ShowResponse, error) {
	name := model.ParseName(req.Model)
	if !name.IsValid() {
		return nil, model.Unqualified(name)
	}
	name, err := getExistingName(name)
	if err != nil {
		return nil, err
	}

	m, err := GetModelCapabilities(name.String())
	if err != nil {
		return nil, err
	}

	modelDetails := api.ModelDetails{
		ParentModel:       m.ParentModel,
		Format:            m.Config.ModelFormat,
		Family:            m.Config.ModelFamily,
		Families:          m.Config.ModelFamilies,
		ParameterSize:     m.Config.ModelType,
		QuantizationLevel: m.Config.FileType,
	}

	if req.System != "" {
		m.System = req.System
	}

	msgs := make([]api.Message, len(m.Messages))
	for i, msg := range m.Messages {
		msgs[i] = api.Message{Role: msg.Role, Content: msg.Content}
	}

	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		return nil, err
	}

	resp := &api.ShowResponse{
		License:      strings.Join(m.License, "\n"),
		System:       m.System,
		Template:     m.Template.String(),
		Details:      modelDetails,
		Messages:     msgs,
		Capabilities: m.Capabilities(),
		ModifiedAt:   mf.FileInfo().ModTime(),
		Requires:     m.Config.Requires,
		// Several integrations crash on a nil/omitempty+empty ModelInfo, so by
		// default we return an empty map.
		ModelInfo: make(map[string]any),
	}

	var params []string
	cs := 30
	for k, v := range m.Options {
		switch val := v.(type) {
		case []any:
			for _, nv := range val {
				params = append(params, fmt.Sprintf("%-*s %#v", cs, k, nv))
			}
		default:
			params = append(params, fmt.Sprintf("%-*s %#v", cs, k, v))
		}
	}
	resp.Parameters = strings.Join(params, "\n")

	if len(req.Options) > 0 {
		if m.Options == nil {
			m.Options = make(map[string]any)
		}
		for k, v := range req.Options {
			m.Options[k] = v
		}
	}

	var sb strings.Builder
	fmt.Fprintln(&sb, "# Modelfile generated by \"yollama show\"")
	modelfile := m.String()
	fmt.Fprintln(&sb, "# To build a new Modelfile based on this, replace FROM with:")
	fmt.Fprintf(&sb, "# FROM %s\n\n", m.ShortName)
	fmt.Fprint(&sb, modelfile)
	resp.Modelfile = sb.String()

	kvData, tensors, err := getModelData(m.ModelPath, req.Verbose)
	if err != nil {
		return nil, err
	}

	resp.Template = selectedModelTemplate(m, kvData)
	if isUnknownQuantization(resp.Details.QuantizationLevel) {
		if fileType := kvData.FileType().String(); !isUnknownQuantization(fileType) {
			resp.Details.QuantizationLevel = fileType
		}
	}

	delete(kvData, "general.name")
	delete(kvData, "tokenizer.chat_template")
	resp.ModelInfo = kvData

	tensorData := make([]api.Tensor, len(tensors.Items()))
	for cnt, t := range tensors.Items() {
		tensorData[cnt] = api.Tensor{Name: t.Name, Type: t.Type(), Shape: t.Shape}
	}
	resp.Tensors = tensorData

	if len(m.ProjectorPaths) > 0 {
		projectorData, _, err := getModelData(m.ProjectorPaths[0], req.Verbose)
		if err != nil {
			return nil, err
		}
		resp.ProjectorInfo = projectorData
	}

	return resp, nil
}

func getModelData(digest string, verbose bool) (ggml.KV, ggml.Tensors, error) {
	maxArraySize := 0
	if verbose {
		maxArraySize = -1
	}
	data, err := llm.LoadModel(digest, maxArraySize)
	if err != nil {
		return nil, ggml.Tensors{}, err
	}

	kv := data.KV()

	if !verbose {
		for k := range kv {
			if t, ok := kv[k].([]any); len(t) > 5 && ok {
				kv[k] = []any{}
			}
		}
	}

	return kv, data.Tensors(), nil
}

func selectedModelTemplate(m *Model, kv ggml.KV) string {
	return m.Template.String()
}

//
// TODO: Split "ListHandler" into modular functions and make callable
//
func (s *Server) ListHandler(c *gin.Context) {
	// 1. Check raw active registry counts before fetching cache data
	//rawManifests, manifestErr := manifest.Manifests(true)
	//if manifestErr == nil {
	//	slog.Info("[YOLLAMA DEBUG] | Direct manifest directory file count fetched:", "count", len(rawManifests))
	//} else {
	//	slog.Error("[YOLLAMA DEBUG] | Direct manifest sweep failed:", "error", manifestErr)
	//}

	// 2. Query cache layer state length
	//slog.Info("[YOLLAMA DEBUG] | Querying model list cache current size...", "cache_len", s.modelCaches.modelList.Len())

	// 3. Process standard call
	models, err := listModels(c.Request.Context())
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	//slog.Info("[YOLLAMA DEBUG] | Total elements exiting ListHandler to client engine payload:", "count", len(models))

	c.JSON(http.StatusOK, api.ListResponse{Models: models})
}


func (s *Server) CopyHandler(c *gin.Context) {
	var r api.CopyRequest
	c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("creating a copy of model %q not possible in version 0.40.4-xc1", r.Source)})
	return
	/*if err := c.ShouldBindJSON(&r); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	src := model.ParseName(r.Source)
	if !src.IsValid() {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("source %q is invalid", r.Source)})
		return
	}
	src, err := getExistingName(src)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	dst := model.ParseName(r.Destination)
	if !dst.IsValid() {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("destination %q is invalid", r.Destination)})
		return
	}
	dst, err = getExistingName(dst)
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if err := CopyModel(src, dst); errors.Is(err, os.ErrNotExist) {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model %q not found", r.Source)})
	} else if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
	}*/
}

func (s *Server) HeadBlobHandler(c *gin.Context) {
	path, err := manifest.BlobsPath(c.Param("digest"))
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	if _, err := os.Stat(path); err != nil {
		c.AbortWithStatusJSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("blob %q not found", c.Param("digest"))})
		return
	}

	c.Status(http.StatusOK)
}

func (s *Server) CreateBlobHandler(c *gin.Context) {
	if ib, ok := intermediateBlobs[c.Param("digest")]; ok {
		p, err := manifest.BlobsPath(ib)
		if err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}

		if _, err := os.Stat(p); errors.Is(err, os.ErrNotExist) {
			slog.Info("evicting intermediate blob which no longer exists", "digest", ib)
			delete(intermediateBlobs, c.Param("digest"))
		} else if err != nil {
			c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		} else {
			c.Status(http.StatusOK)
			return
		}
	}

	path, err := manifest.BlobsPath(c.Param("digest"))
	if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	_, err = os.Stat(path)
	switch {
	case errors.Is(err, os.ErrNotExist):
		// noop
	case err != nil:
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	default:
		c.Status(http.StatusOK)
		return
	}

	layer, err := manifest.NewLayer(c.Request.Body, "")
	if err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}

	if layer.Digest != c.Param("digest") {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("digest mismatch, expected %q, got %q", c.Param("digest"), layer.Digest)})
		return
	}

	c.Status(http.StatusCreated)
}

func isLocalIP(ip netip.Addr) bool {
	if interfaces, err := net.Interfaces(); err == nil {
		for _, iface := range interfaces {
			addrs, err := iface.Addrs()
			if err != nil {
				continue
			}

			for _, a := range addrs {
				if parsed, _, err := net.ParseCIDR(a.String()); err == nil {
					if parsed.String() == ip.String() {
						return true
					}
				}
			}
		}
	}

	return false
}

func allowedHost(host string) bool {
	host = strings.ToLower(host)

	if hostname, err := os.Hostname(); err == nil && host == strings.ToLower(hostname) {
		return true
	}

	return true
}

func (s *Server) GenerateRoutes() (http.Handler, error) {
	corsConfig := cors.DefaultConfig()
	corsConfig.AllowWildcard = true
	corsConfig.AllowBrowserExtensions = true
	corsConfig.AllowHeaders = []string{
		"Authorization",
		"Content-Type",
		"User-Agent",
		"Accept",
		"X-Requested-With",
		"X-Job-Id",
	}
	corsConfig.AllowOrigins = envconfig.AllowedOrigins()

	r := gin.Default()
	r.HandleMethodNotAllowed = true
	r.Use(
		cors.New(corsConfig),
	)

	// General
	r.HEAD("/", func(c *gin.Context) { c.String(http.StatusOK, "Yollama is running ", gin.H{"Version": version.Version}) })
	r.GET("/", func(c *gin.Context) { c.String(http.StatusOK, "Yollama is running ", gin.H{"Version": version.Version}) })
	r.HEAD("/api/version", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"Version": version.Version}) })
	r.GET("/api/version", func(c *gin.Context) { c.JSON(http.StatusOK, gin.H{"Version": version.Version}) })

	// Local model cache management (new implementation is at end of function)
	r.POST("/api/pull", s.PullHandler)
	r.HEAD("/api/tags", s.ListHandler)
	r.GET("/api/tags", s.ListHandler)
	r.POST("/api/show", s.ShowHandler)
	r.DELETE("/api/delete", s.DeleteHandler)
	r.GET("/api/loaded", s.LoadedModelsHandler)

	// Create
	r.POST("/api/create", s.CreateHandler)
	r.POST("/api/blobs/:digest", s.CreateBlobHandler)
	r.HEAD("/api/blobs/:digest", s.HeadBlobHandler)
	r.POST("/api/copy", s.CopyHandler)

	// Inference
	chatHandlers := append(
		[]gin.HandlerFunc{detachedChatMiddleware()},
		s.withInferenceRequestLogging("/api/chat", s.ChatHandler)...,
	)
	r.POST("/api/chat", chatHandlers...)
	r.GET("/api/job/:id", handleStreamJobGin)

	// Stop (Single - favors stop without unload per-jobID)
	// 		(Note: Will unload model if no JobID is provided)
	r.POST("/api/stop", s.StopModelHandler)

	// Unload (Single or All)
	r.POST("/api/unload", s.UnloadModelHandler)
	r.POST("/api/stop_all", s.UnloadAllModelsHandler)

	return r, nil
}

// getYollamaTLSConfigPath returns the full path to the yollama_tls.conf file.
func getYollamaTLSConfigPath() (string, error) {
    // 1. Get the dynamic home directory path
    homeUserDir, err := os.UserHomeDir()
    if err != nil {
        log.Fatalf("Error no such directory found: %v", err)
    }

    // 2. Safely join the home directory with the .yollama folder
    ollamaPath := filepath.Join(homeUserDir, ".yollama")
    fmt.Println("Yollama directory:", ollamaPath)

    tlsConfigPath := filepath.Join(ollamaPath, "yollama_tls.conf")
    return tlsConfigPath, err
}

// readYollamaTLSConfig reads the config file and returns true if TLS is enabled.
// The file should contain either 1 (true) or 0 (false).
func readYollamaTLSConfig(tlsConfigPath string) (bool, error) {
    // Read entire file into byte slice
    tlsConfigData, err := os.ReadFile(tlsConfigPath)
    if err != nil {
        return false, fmt.Errorf("failed to read file: %w", err)
    }

    // Convert bytes to string (trim whitespace and newlines)
    tlsValue := strings.TrimSpace(string(tlsConfigData))

    // Convert string to integer
    numTLS, err := strconv.Atoi(tlsValue)
    if err != nil {
        return false, fmt.Errorf("error converting configured TLS value str to num")
    }

    // 1 = true (enable TLS), anything else (incl. 0) = false
    return numTLS == 1, nil
}

func Serve(ln net.Listener) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))
	slog.Info("[YOLLAMA] | Server config", "env", envconfig.Values())
	slog.Info(fmt.Sprintf("[YOLLAMA] | Remote services disabled"))

	blobsDir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}
	if err := fixBlobs(blobsDir); err != nil {
		return err
	}

	if !envconfig.NoPrune() {
		/*if _, err := manifest.Manifests(false); err != nil {
			slog.Warn("[YOLLAMA] | corrupt manifests detected, skipping prune operation.  Re-pull or delete to clear", "error", err)
		} else {
			// clean up unused layers and manifests
			if err := PruneLayers(); err != nil {
				return err
			}

			manifestsPath := manifest.Path()
			if err := manifestsPath.Remove(); err != nil {
				return err
			}
		}*/
	}

	s := &Server{
		addr:        ln.Addr(),
		modelCaches: newModelCaches(),
	}
	if err := s.initRequestLogging(); err != nil {
		return err
	}

	h, err := s.GenerateRoutes()
	if err != nil {
		return err
	}

	http.Handle("/", h)

	ctx, done := context.WithCancel(context.Background())
	schedCtx, schedDone := context.WithCancel(ctx)
	sched := InitScheduler(schedCtx)
	s.sched = sched
	s.modelCaches.Start(ctx)

	slog.Info(fmt.Sprintf("[YOLLAMA] | Started on IP-Address: %s", ln.Addr()))
	slog.Info(fmt.Sprintf("[YOLLAMA] | Build Version: %s", version.Version))
	srvr := &http.Server{
		// Use http.DefaultServeMux so we get net/http/pprof for
		// free.
		Handler: nil,
	}

	// listen for a ctrl+c and stop any loaded llm
	signals := make(chan os.Signal, 1)
	signal.Notify(signals, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-signals
		srvr.Close()
		schedDone()
		sched.unloadAllRunners()
		ModelLoadedNum = 0
		done()
	}()

	s.sched.Run(schedCtx)

	// Retrieve GPU information so we can get log messages before loading a model
	// This will log warnings to the log in case we have problems with detected GPUs
	gpus := discover.GPUDevices(ctx, nil)
	discover.LogDetails(gpus)

	var totalVRAM uint64
	for _, gpu := range gpus {
		totalVRAM += gpu.TotalMemory - envconfig.GpuOverhead()
	}

	// Set default context (User settings will override)
	s.defaultNumCtx = 4096

	slog.Info("[YOLLAMA] | Server VRAM and Default Context Tokens")
	slog.Info("[YOLLAMA] | Available VRAM:", format.HumanBytes2(totalVRAM))
	slog.Info("[YOLLAMA] | Context Tokens:", s.defaultNumCtx)

    // Check for yollama_tls.conf config for server mode
    pathTLSConfig, err := getYollamaTLSConfigPath()
    if err != nil {
        slog.Error("[YOLLAMA] | 🔒❌ Failed to resolve TLS config path.", "error", err)
        return err
    } else {
        slog.Info(fmt.Sprintf("[YOLLAMA] | ✅ Fetched configured TLS config path: %s\n", pathTLSConfig))
    }

    // Read the TLS enable/disable value (1 = true, 0 = false)
    tlsEnabled, err := readYollamaTLSConfig(pathTLSConfig)
    if err != nil {
        // Fallback to plain HTTP config
        slog.Warn("[YOLLAMA] | 🔒⚠️ TLS config unreadable; defaulting to plain HTTP mode.", "error", err)
        tlsEnabled = false
    } else if tlsEnabled {
        slog.Info(fmt.Sprintf("[YOLLAMA] | ✅ Fetched configured TLS enabled value: %t", tlsEnabled))
    } else {
    	slog.Info(fmt.Sprintf("[YOLLAMA] | ✅ Fetched configured TLS enabled value: %t", tlsEnabled))
    }

    var serveErr error
    fNoFallbackHTTP := true
    if tlsEnabled {
        slog.Info("[YOLLAMA] | 🔒❔ Enabling Native TLS/HTTPS wrapper on listener...")

        certFile := "./localhost+3.pem"
        keyFile := "./localhost+3-key.pem"

        // Load mkcert certificate keys
        cert, err := tls.LoadX509KeyPair(certFile, keyFile)
        if err != nil {
            slog.Error("[YOLLAMA] | 🔒❌ Failed to load SSL certificates. Make sure they are in the binary folder!", "error", err)
            fNoFallbackHTTP = false
        } else {
            slog.Info("[YOLLAMA] | 🔒✅ Loaded SSL certificates, TLS/HTTPS wrapper enabled!")
        }

        if fNoFallbackHTTP {
        	// Setup standard TLS Configuration
        	tlsConfig := &tls.Config{
            	Certificates: []tls.Certificate{cert},
        	}

        	// Wrap raw network listener in TLS container
        	tlsListener := tls.NewListener(ln, tlsConfig)

        	// Serve over TLS
        	serveErr = srvr.Serve(tlsListener)

        	slog.Info("[YOLLAMA] | 🔒🌐 Serving in TLS/SSL HTTPS mode (TLS enabled via config).")
    	} else {
    		// Fallback to Serve over plain HTTP
        	serveErr = srvr.Serve(ln)

        	slog.Info("[YOLLAMA] | 🌐 Falling back to HTTP mode (TLS disabled via Certificate Error).")
    	}
    } else {
        slog.Info("[YOLLAMA] | 🌐 Serving in plain HTTP mode (TLS disabled via config).")

        // Serve over plain HTTP
        serveErr = srvr.Serve(ln)
    }

    // If server is closed from the signal handler, wait for the ctx to be done
    // otherwise error out quickly
    if !errors.Is(serveErr, http.ErrServerClosed) {
        return serveErr
    }
    <-ctx.Done()
    return nil
}

func (s *Server) LoadedModelsHandler(c *gin.Context) {
	// Get from scheduler
	activeSnapshot := s.sched.loadedModels()

	// If no models are loaded, return an empty array
	if activeSnapshot == nil {
		activeSnapshot = []loadedModel{}
	}

	// Respond back to client
	c.JSON(http.StatusOK, gin.H{
		"models": activeSnapshot,
	})
}

func (s *Server) CmdLoadedModelsHandler() ([]loadedModel) {
	// Get from scheduler
	activeSnapshot := s.sched.loadedModels()

	// If no models are loaded, return an empty array
	if activeSnapshot == nil {
		activeSnapshot = []loadedModel{}
	}

	return activeSnapshot
}

func waitForStream(c *gin.Context, ch chan any) {
	c.Header("Content-Type", "application/json")
	var latest api.ProgressResponse
	for resp := range ch {
		switch r := resp.(type) {
		case api.ProgressResponse:
			latest = r
		case gin.H:
			status, ok := r["status"].(int)
			if !ok {
				status = http.StatusInternalServerError
			}
			errorMsg, ok := r["error"].(string)
			if !ok {
				errorMsg = "unknown error"
			}
			c.JSON(status, gin.H{"error": errorMsg})
			return
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": "unknown message type"})
			return
		}
	}

	c.JSON(http.StatusOK, latest)
}

func streamResponse(c *gin.Context, ch chan any) {
	c.Header("Content-Type", "application/x-ndjson")
	c.Stream(func(w io.Writer) bool {
		val, ok := <-ch
		if !ok {
			return false
		}

		// errors are provided as a gin.H with an "error" field and
		// an optional "status" field.  For errors that are streamed
		// before any content, we need to set the status code and
		// content type for the error.
		h, ok := val.(gin.H)
		if ok {
			e, ok := h["error"].(string)
			if ok {
				status, ok := h["status"].(int)

				if !ok {
					status = http.StatusInternalServerError
				}

				if !c.Writer.Written() {
					c.Header("Content-Type", "application/json")
					c.JSON(status, gin.H{"error": e})
				} else {
					err := json.NewEncoder(c.Writer).Encode(gin.H{"error": e})

					if err != nil {
						slog.Error("[YOLLAMA] | Stream-Response failed to encode json error", "error", err)
					}
				}

				return false
			}
		}

		bts, err := json.Marshal(val)
		if err != nil {
			slog.Info(fmt.Sprintf("[YOLLAMA] | Stream-Response: json.Marshal failed with %s", err))

			return false
		}

		// Delineate chunks with new-line delimiter
		bts = append(bts, '\n')
		_, w_err := w.Write(bts)
		if w_err != nil {
			slog.Info(fmt.Sprintf("[YOLLAMA] | Stream-Response: w.Write failed with %s", err))

			return false
		}

		return true
	})
}

func optionsForPrompt(opts *api.Options, runner llm.LlamaServer) *api.Options {
	if opts == nil || runner == nil {
		return opts
	}

	ctxLen := runner.ContextLength() 
	if ctxLen > 0 && opts.NumCtx > ctxLen {
		copied := *opts
		copied.NumCtx = ctxLen
		return &copied
	}

	return opts
}

type chatExecutionMode int

const (
	chatExecutionModeNative chatExecutionMode = iota
)

func chatModeForModel(m *Model) chatExecutionMode {
	return chatExecutionModeNative
}

func writeChatResponse(c *gin.Context, req api.ChatRequest, ch chan any) {
	if req.Stream != nil && !*req.Stream {
		var resp api.ChatResponse
		var allLogprobs []api.Logprob
		var sbThinking strings.Builder
		var sbContent strings.Builder
		for rr := range ch {
			switch t := rr.(type) {
			case api.ChatResponse:
				sbThinking.WriteString(t.Message.Thinking)
				sbContent.WriteString(t.Message.Content)
				resp = t
				if len(t.Logprobs) > 0 {
					allLogprobs = append(allLogprobs, t.Logprobs...)
				}
			case gin.H:
				msg, ok := t["error"].(string)
				if !ok {
					msg = "[YOLLAMA] | Unexpected error format in response"
				}

				status, ok := t["status"].(int)
				if !ok {
					status = http.StatusInternalServerError
				}

				c.JSON(status, gin.H{"error": msg})
				return
			default:
				c.JSON(http.StatusInternalServerError, gin.H{"error": "[YOLLAMA] | Unexpected response"})
				return
			}
		}

		resp.Message.Content = sbContent.String()
		resp.Message.Thinking = sbThinking.String()
		resp.Logprobs = allLogprobs

		c.JSON(http.StatusOK, resp)
		return
	}

	streamResponse(c, ch)
}

func (s *Server) ChatHandler(c *gin.Context) {
	var req api.ChatRequest
	msg := "Chat Handler Started"
	slog.Info("[YOLLAMA] | ChatHandler:", msg)

	if err := c.ShouldBindJSON(&req); errors.Is(err, io.EOF) {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": "missing request body"})
		return
	} else if err != nil {
		c.AbortWithStatusJSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}

	name := modelRef.Name
	name, err = getExistingName(name)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}

	m, err := GetModelCapabilities(name.String())
	if err != nil {
		switch {
		case os.IsNotExist(err):
			c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		case err.Error() == errtypes.InvalidModelNameErrMsg:
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		default:
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	fUnloadAndExpire := s.handleChatUnloadModel(c, req, m)
	if fUnloadAndExpire {
		msg = "Received model runner-expire request, Model is unloaded!"
		slog.Info("[YOLLAMA] | ChatHandler:", msg)
		return
	}

	capable := []model.Capability{model.CapabilityCompletion}
	modelCaps := m.Capabilities()
	// Override "OFF" thinking if user requested "ON"
	// NOTE: This will be refactored, for now use master-
	// override toggle via yollama-think.conf which is
	// set in 'llama-server.go' during llama.cpp call(s).
	req.Think = nil
	if slices.Contains(modelCaps, model.CapabilityThinking) {
		if req.Think != nil {
			msg = "Thinking/Reasoning is supported and selected, Thinking/Reasoning enabled"
			slog.Info("[YOLLAMA] | ChatHandler:", msg)
			req.Think = &api.ThinkValue{Value: true}
		} else {
			msg = "Thinking/Reasoning is supported but not selected, Thinking/Reasoning disabled"
			slog.Info("[YOLLAMA] | ChatHandler:", msg)
			req.Think = nil
		}
	} else {
		msg = "Thinking/Reasoning not supported for current model, Thinking/Reasoning disabled"
		slog.Info("[YOLLAMA] | ChatHandler:", msg)
		req.Think = nil
	}

	r, m, opts, err := s.scheduleRunner(c.Request.Context(), m, capable, req.Options, req.KeepAlive)
	if errors.Is(err, errCapabilityCompletion) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support chat", req.Model)})
		return
	} else if err != nil {
		handleScheduleError(c, req.Model, err)
		return
	}

	msgs := append(m.Messages, req.Messages...)
	if req.Messages[0].Role != "system" {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("%q does not support chat", req.Model)})
		return
	}

	fLoadAndRunner := s.handleChatLoadModel(c, req, m)
	if fLoadAndRunner {
		msg = "Received model load request, Model is now loaded!"
		slog.Info("[YOLLAMA] | ChatHandler:", msg)
		return
	}

	s.handleNativeChat(c, req, m, r, opts, msgs)

	return
}

func (s *Server) handleNativeChat(c *gin.Context, req api.ChatRequest, m *Model, r llm.LlamaServer, opts *api.Options, msgs []api.Message) {
	slog.Info("[YOLLAMA] | Native_Chat status: Started")
	nativeReq := llm.ChatRequest{
		Messages:    msgs,
		Format:      req.Format,
		Options:     opts,
		Think:       req.Think,
	}
	var err error
	nativeReq = nativeReq
	if err != nil {
		slog.Error("[YOLLAMA] | Native_Chat error", "error", err)
		var serr api.StatusError
		if errors.As(err, &serr) {
			c.JSON(serr.StatusCode, gin.H{"error": serr.ErrorMessage})
		} else {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		}
		return
	}

	ch := make(chan any)
	go func() {
		defer close(ch)
		slog.Info("[YOLLAMA] | Native_Chat status: Chat make is running")
		err := r.Chat(c.Request.Context(), nativeReq, func(r llm.ChatResponse) {
			res := api.ChatResponse{
				Model:     req.Model,
				CreatedAt: time.Now().UTC(),
				Message:   r.Message,
				Done:      r.Done,
				Metrics: api.Metrics{
					PromptEvalCount:    r.PromptEvalCount,
					PromptEvalDuration: r.PromptEvalDuration,
					EvalCount:          r.EvalCount,
					EvalDuration:       r.EvalDuration,
				},
			}

			if r.Done {
				res.DoneReason = r.DoneReason.String()
			}

			ch <- res
		})
		if err != nil {
			s.sched.expireRunnersForRuntimeOOM(m, err)
			var serr api.StatusError
			if errors.As(err, &serr) {
				ch <- gin.H{"error": serr.ErrorMessage, "status": serr.StatusCode}
			} else {
				ch <- gin.H{"error": err.Error()}
			}
		}
	}()
	writeChatResponse(c, req, ch)
}

func (s *Server) handleChatLoadModel(c *gin.Context, req api.ChatRequest, m *Model) (bool) {
	// Load model
	if req.Messages[0].Content == "0xec_load" {// old code: len(req.Messages) == 0 && 
		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "load",
		})

		return true
	}

	return false
}

func (s *Server) handleChatUnloadModel(c *gin.Context, req api.ChatRequest, m *Model) (bool) {
	// Unload model (Expire the runner)
	if req.Messages[0].Content == "0xfe_unload" {
		s.sched.expireRunner(m)

		c.JSON(http.StatusOK, api.ChatResponse{
			Model:      req.Model,
			CreatedAt:  time.Now().UTC(),
			Message:    api.Message{Role: "assistant"},
			Done:       true,
			DoneReason: "unload",
		})

		return true
	}

	return false
}

func handleScheduleError(c *gin.Context, name string, err error) {
	switch {
	case errors.Is(err, errCapabilities), errors.Is(err, errRequired):
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
	case errors.Is(err, context.Canceled):
		c.JSON(499, gin.H{"error": "request canceled"})
	case errors.Is(err, ErrMaxQueue):
		c.JSON(http.StatusServiceUnavailable, gin.H{"error": err.Error()})
	case errors.Is(err, os.ErrNotExist):
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("[YOLLAMA] | Model %q not found, try pulling it first", name)})
	default:
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
	}
}