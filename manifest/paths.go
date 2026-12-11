package manifest

import (
    "errors"
    "fmt"
    "os"
    "path/filepath"
    "strings"
    "log/slog"

    "github.com/EnlistedGhost/Yollama/envconfig"
    "github.com/EnlistedGhost/Yollama/types/model"
)

var ErrInvalidDigestFormat = errors.New("invalid digest format")
var fThrewConsoleLog = 0
var fThrewConsoleErr = false

// get_Aux_Model_Path returns the full path to the llama-cpp_v.conf file.
func get_Aux_Model_Path() (string, error) {
    rootDir, err := os.UserHomeDir()
    if err != nil {
        fmt.Errorf("[YOLLAMA] | ❌ Aux model (secondary) pathing file error: %v", err)
        return "", err
    }

    v_file_path := filepath.Join(rootDir, ".yollama")
    if fThrewConsoleLog < 3 {
        fmt.Println("Aux model Config - Checking Primary Directory:", v_file_path)
    }
    fThrewConsoleLog++

    v_Llama_Path := filepath.Join(v_file_path, "yollama_paths.conf")
    return v_Llama_Path, err
}

// read_Aux_Model_Paths reads the config file and returns all configured paths.
// Supports newline-separated or comma-separated paths.
func read_Aux_Model_Paths(found_model_aux_path string) ([]string, error) {
    content, err := os.ReadFile(found_model_aux_path)
    if err != nil {
        return nil, fmt.Errorf("[YOLLAMA] | failed to read aux model config file: %w", err)
    }

    // Split by newlines and/or commas
    rawPaths := strings.FieldsFunc(string(content), func(r rune) bool {
        return r == '\n' || r == ','
    })

    var paths []string
    for _, p := range rawPaths {
        trimmed := strings.TrimSpace(p)
        if trimmed != "" && trimmed != "None" {
            paths = append(paths, trimmed)
        }
    }

    return paths, nil
}

// report_Aux_Model_Paths returns all configured auxiliary model manifest directories.
func report_Aux_Model_Paths() ([]string, error) {
    path_aux_models, err := get_Aux_Model_Path()
    if err != nil {
        fmt.Errorf("[YOLLAMA] | ❌ Failed to resolve aux model-location config file path.", "error", err)
        return nil, err
    }

    if fThrewConsoleLog < 3 {
        fmt.Printf("[YOLLAMA] | ✅ Fetched configured aux model-location file path: %s\n", path_aux_models)
    }
    fThrewConsoleLog++

    aux_paths, err := read_Aux_Model_Paths(path_aux_models)
    if err != nil {
        if !fThrewConsoleErr {
            fmt.Printf("[YOLLAMA] | ⚠️ Llama.cpp aux model-location file unreadable; defaulting to empty list", "error", err)
        }
        fThrewConsoleErr = true
        return nil, err
    }

    if fThrewConsoleLog < 3 {
        fmt.Printf("[YOLLAMA] | ✅ Fetched aux model-location file with %d paths\n", len(aux_paths))
    }
    fThrewConsoleLog++

    return aux_paths, nil
}

func report_Primary_Model_Path() (string, error) {
    path := filepath.Join(envconfig.Models(), "manifests")
    if err := os.MkdirAll(path, 0o755); err != nil {
        return "", fmt.Errorf("%w: ensure path elements are traversable", err)
    }
    return path, nil
}

func PrimaryPath() (string, error) {
    pimeModelPath, err := report_Primary_Model_Path()
    if err != nil {
        return "", fmt.Errorf("Primary file path Check Failure!")
    }
    return pimeModelPath, nil
}

// AuxPaths returns all auxiliary manifest directories (each with "manifests" subfolder).
func AuxPaths() ([]string, error) {
    auxBasePaths, err := report_Aux_Model_Paths()
    if err != nil {
        return nil, fmt.Errorf("Aux file path Check Failure!")
    }

    var manifestDirs []string
    for _, basePath := range auxBasePaths {
        manifestDir := filepath.Join(basePath, "manifests")
        if err := os.MkdirAll(manifestDir, 0o755); err != nil {
            return nil, fmt.Errorf("%w: ensure path elements are traversable", err)
        }
        manifestDirs = append(manifestDirs, manifestDir)
    }

    return manifestDirs, nil
}

// PathResult holds the result of a path resolution.
type PathResult struct {
    PrimaryPath string
    AuxPaths    []string
    HasAux      bool
    Error       error
}

// Path returns all model storage paths (primary + auxiliaries).
func Path() *PathResult {
    result := &PathResult{}

    // Primary path
    primary, err := PrimaryPath()
    if err != nil {
        if !fThrewConsoleErr {
            fmt.Printf("[YOLLAMA] | ⚠️ Primary Model-Storage location and pathing disabled!")
        }
        fThrewConsoleErr = true
        result.Error = err
    } else {
        result.PrimaryPath = primary
    }

    // Auxiliary paths
    auxPaths, auxErr := AuxPaths()
    if auxErr != nil {
        if !fThrewConsoleErr {
            fmt.Printf("[YOLLAMA] | ⚠️ Auxiliary Model-Storage location and pathing disabled!")
        }
        fThrewConsoleErr = true
        result.Error = auxErr
    } else {
        result.AuxPaths = auxPaths
        result.HasAux = len(auxPaths) > 0
    }

    if result.Error != nil && !result.HasAux {
        return result
    }

    return result
}

// ScanAllManifests returns a combined list of manifests from all configured directories.
func ScanAllManifests() ([]string, error) {
    result := Path()
    if result.Error != nil {
        return nil, result.Error
    }

    foundModels := make(map[string]bool)

    scanDir := func(basePath string) {
        if basePath == "" || basePath == "None" {
            return
        }
        _ = filepath.WalkDir(basePath, func(path string, d os.DirEntry, walkErr error) error {
            if walkErr != nil || d.IsDir() {
                return nil
            }
            relPath, err := filepath.Rel(basePath, path)
            if err == nil {
                foundModels[relPath] = true
            }
            return nil
        })
    }

    // Scan primary directory
    scanDir(result.PrimaryPath)

    // Scan all auxiliary directories
    for _, auxPath := range result.AuxPaths {
        scanDir(auxPath)
    }

    var allModels []string
    for modelPath := range foundModels {
        allModels = append(allModels, modelPath)
    }

    return allModels, nil
}

// PathForName returns the path to the manifest file for a specific model name.
// Checks primary first, then auxiliary paths in order.
func PathForName(n model.Name) (string, error) {
    if !n.IsValid() {
        return "", os.ErrNotExist
    }

    result := Path()
    if result.Error != nil && result.PrimaryPath == "" {
        return "", result.Error
    }

    candidatePaths := append([]string{result.PrimaryPath}, result.AuxPaths...)

    for _, baseDir := range candidatePaths {
        fullPath := filepath.Join(baseDir, n.Filepath())
        if _, err := os.ReadFile(fullPath); err == nil {
            return fullPath, nil
        }
    }

    return "", fmt.Errorf("manifest not found for model: %s", n)
}

// PathForPull returns the path to create a new manifest during model pull.
// Prefers last auxiliary path if configured, otherwise uses primary.
func PathForPull(n model.Name) (string, error) {
    if !n.IsValid() {
        return "", os.ErrNotExist
    }

    result := Path()
    
    var baseDir string
    // Use LAST aux path so newest drive gets new models
    if result.HasAux && len(result.AuxPaths) > 0 {
        lastIdx := len(result.AuxPaths) - 1
        baseDir = result.AuxPaths[lastIdx]
    } else if result.PrimaryPath != "" {
        baseDir = result.PrimaryPath
    } else {
        return "", fmt.Errorf("no valid storage location available")
    }

    slog.Info(fmt.Sprintf("[YOLLAMA] Pull destination set to: %s", baseDir))
    return filepath.Join(baseDir, n.Filepath()), nil
}

// BlobsPath returns the path to a blob file, checking all configured locations.
func BlobsPath(digest string) (string, error) {
    digest = strings.ReplaceAll(digest, ":", "-")

    result := Path()
    if result.Error != nil && !result.HasAux && result.PrimaryPath == "" {
        return "", result.Error
    }

    // Build all possible blob directories to check
    var blobDirs    []string
    primaryBase     := ""
    auxBase         := ""

    if result.PrimaryPath != "" {
        primaryBase = filepath.Dir(result.PrimaryPath)
        blobDirs = append(blobDirs, primaryBase)
    }

    for _, auxManifestDir := range result.AuxPaths {
        auxBase = filepath.Dir(auxManifestDir)
        blobDirs = append(blobDirs, auxBase)
    }

    // Check each blob directory for the file
    for _, dir := range blobDirs {
        blobsDestPath := filepath.Join(dir, "blobs")
        blobPath := filepath.Join(blobsDestPath, digest)
        if _, err := os.Lstat(blobPath); err == nil {
            return blobPath, nil
        }
    }

    // Default to primary path if not found anywhere
    primaryBlobDir := ""
    if result.PrimaryPath != "" {
        lastIdx := len(result.AuxPaths) - 1
        blobsDestPath := filepath.Join(result.AuxPaths[lastIdx], "blobs")
        primaryBlobDir = filepath.Dir(blobsDestPath)
    } else if len(blobDirs) > 0 {
        blobsDestPath := filepath.Join(result.PrimaryPath, "blobs")
        primaryBlobDir = filepath.Dir(blobsDestPath)
    }

    dirPath := primaryBlobDir
    if digest == "" {
        return dirPath, nil
    }

    fullPath := filepath.Join(dirPath, digest)
    if err := os.MkdirAll(dirPath, 0o755); err != nil {
        return "", fmt.Errorf("%w: ensure path elements are traversable", err)
    }

    return fullPath, nil
}

// PruneDirectory removes empty directories recursively.
func PruneDirectory(path string) error {
    info, err := os.Lstat(path)
    if err != nil {
        return err
    }

    if info.IsDir() && info.Mode()&os.ModeSymlink == 0 {
        entries, err := os.ReadDir(path)
        if err != nil {
            return err
        }

        for _, entry := range entries {
            err := PruneDirectory(filepath.Join(path, entry.Name()))
            if err != nil {
                return err
            }
        }

        entries, err = os.ReadDir(path)
        if err != nil {
            return err
        }

        if len(entries) > 0 {
            return nil
        }

        return os.Remove(path)
    }

    return nil
}