package manifest

import (
    "crypto/sha256"
    "encoding/hex"
    "encoding/json"
    "fmt"
    "io"
    "log/slog"
    "os"
    "path/filepath"
    "strings"

    "github.com/EnlistedGhost/Yollama/types/model"
)

type Manifest struct {
    SchemaVersion int     `json:"schemaVersion"`
    MediaType     string  `json:"mediaType"`
    Config        Layer   `json:"config"`
    Layers        []Layer `json:"layers"`

    filepath string
    fi       os.FileInfo
    digest   string
}

func (m *Manifest) Size() (size int64) {
    for _, layer := range append(m.Layers, m.Config) {
        size += layer.Size
    }

    return
}

func (m *Manifest) Digest() string {
    return m.digest
}

func (m *Manifest) FileInfo() os.FileInfo {
    return m.fi
}

// ReadConfigJSON reads and unmarshals a config layer as JSON.
func (m *Manifest) ReadConfigJSON(configPath string, v any) error {
    for _, layer := range m.Layers {
        if layer.MediaType == "application/vnd.yollama.image.json" && layer.Name == configPath {
            blobPath, err := BlobsPath(layer.Digest)
            if err != nil {
                return err
            }
            data, err := os.ReadFile(blobPath)
            if err != nil {
                return err
            }
            return json.Unmarshal(data, v)
        }
    }
    return fmt.Errorf("config %q not found in manifest", configPath)
}

func (m *Manifest) Remove() error {
    if err := os.Remove(m.filepath); err != nil {
        return err
    }

    result := Path()

    // Clean up primary empty folders
    if result.PrimaryPath != "" && result.PrimaryPath != "None" {
        if err := PruneDirectory(result.PrimaryPath); err != nil {
            return err
        }
    }

    // Clean up all auxiliary empty folders if configured
    for _, auxPath := range result.AuxPaths {
        if auxPath != "" && auxPath != "None" {
            _ = PruneDirectory(auxPath)
        }
    }

    return nil
}

// RemoveLayers deletes the layers no other manifest references. The digests it
// removed are returned even alongside an error, so callers can clean up
// anything derived from them.
func (m *Manifest) RemoveLayers() ([]string, error) {
    ms, err := Manifests(true)
    if err != nil {
        return nil, err
    }

    // Build set of digests still in use by other manifests
    inUse := make(map[string]struct{})
    for _, other := range ms {
        for _, layer := range append(other.Layers, other.Config) {
            if layer.Digest != "" {
                inUse[layer.Digest] = struct{}{}
            }
        }
    }

    // Remove layers not used by any other manifest
    var removed []string
    for _, layer := range append(m.Layers, m.Config) {
        if layer.Digest == "" {
            continue
        }
        if _, used := inUse[layer.Digest]; used {
            continue
        }
        blob, err := BlobsPath(layer.Digest)
        if err != nil {
            return removed, err
        }
        if err := os.Remove(blob); os.IsNotExist(err) {
            slog.Debug("layer does not exist", "digest", layer.Digest)
        } else if err != nil {
            return removed, err
        }
        removed = append(removed, layer.Digest)
    }

    return removed, nil
}

func ParseNamedManifest(n model.Name) (*Manifest, error) {
    if !n.IsFullyQualified() {
        return nil, model.Unqualified(n)
    }

    p, err := PathForName(n)
    if err != nil {
        return nil, err
    }

    var m Manifest
    f, err := os.Open(p)
    if err != nil {
        return nil, err
    }
    defer f.Close()

    fi, err := f.Stat()
    if err != nil {
        return nil, err
    }

    sha256sum := sha256.New()
    if err := json.NewDecoder(io.TeeReader(f, sha256sum)).Decode(&m); err != nil {
        return nil, err
    }

    m.filepath = p
    m.fi = fi
    m.digest = hex.EncodeToString(sha256sum.Sum(nil))
    return &m, nil
}

func WriteManifest(name model.Name, config Layer, layers []Layer) error {
    result := Path()
    if result.Error != nil && result.PrimaryPath == "" {
        return result.Error
    }

    var baseDir string
    if result.HasAux && len(result.AuxPaths) > 0 {
        lastIdx := len(result.AuxPaths) - 1
        baseDir = result.AuxPaths[lastIdx]
    } else if result.PrimaryPath != "" {
        baseDir = result.PrimaryPath
    } else {
        return fmt.Errorf("no valid storage location available")
    }

    p := filepath.Join(baseDir, name.Filepath())
    if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
        return err
    }

    f, err := os.Create(p)
    if err != nil {
        return err
    }
    defer f.Close()

    m := Manifest{
        SchemaVersion: 2,
        MediaType:     "application/vnd.docker.distribution.manifest.v2+json",
        Config:        config,
        Layers:        layers,
    }

    return json.NewEncoder(f).Encode(m)
}

// walkDir recursively walks a single directory tree and returns found manifests.
// Refactored with assistance - EnlistedGhost/Yollama 2025-2026
func walkDir(basePath, currentPath string) (map[model.Name]*Manifest, error) {
    ms := make(map[model.Name]*Manifest)

    entries, err := os.ReadDir(currentPath)
    if err != nil {
        return ms, nil // Don't fail on empty/inaccessible dirs
    }

    for _, entry := range entries {
        fullPath := filepath.Join(currentPath, entry.Name())

        fi, err := os.Lstat(fullPath)
        if err != nil {
            continue
        }

        if fi.IsDir() {
            // Recurse into subdirectories
            subMs, _ := walkDir(basePath, fullPath)
            for k, v := range subMs {
                ms[k] = v
            }
        } else {
            // Handle symlinks vs regular files
            if fi.Mode()&os.ModeSymlink != 0 {
                targetPath, err := os.Readlink(fullPath)
                if err == nil {
                    if !filepath.IsAbs(targetPath) {
                        targetPath = filepath.Join(filepath.Dir(fullPath), targetPath)
                    }
                    resolvedFi, err := os.Stat(targetPath)
                    if err == nil {
                        fi = resolvedFi
                    }
                }
            }

            rel, err := filepath.Rel(basePath, fullPath)
            if err != nil {
                continue
            }

            n := model.ParseNameFromFilepath(rel)
            if !n.IsValid() {
                n = model.ParseName(strings.ReplaceAll(rel, string(filepath.Separator), "/"))
                if !n.IsValid() {
                    continue
                }
            }

            m, err := ParseNamedManifest(n)
            if err != nil {
                slog.Warn("[YOLLAMA] | failed to parse manifest", "path", fullPath, "error", err)
                continue
            }

            if m.fi == nil {
                m.fi = fi
            }

            ms[n] = m
        }
    }

    return ms, nil
}

// Manifests returns all manifests across all configured paths.
// Refactored with assistance - EnlistedGhost/Yollama 2025-2026
func Manifests(continueOnError bool) (map[model.Name]*Manifest, error) {
    result := Path()
    if result.Error != nil && !result.HasAux && result.PrimaryPath == "" {
        return nil, result.Error
    }

    // Collect all paths to scan
    var targetDirs []string
    if result.PrimaryPath != "" && result.PrimaryPath != "None" {
        targetDirs = append(targetDirs, result.PrimaryPath)
    }
    for _, auxPath := range result.AuxPaths {
        if auxPath != "" && auxPath != "None" {
            targetDirs = append(targetDirs, auxPath)
        }
    }

    // Combine all manifests into one map
    combined := make(map[model.Name]*Manifest)

    for _, baseDir := range targetDirs {
        fmt.Printf("[YOLLAMA DEBUG] | Actively sweeping directory: %s\n", baseDir)
        ms, err := walkDir(baseDir, baseDir)
        
        if err != nil && !continueOnError {
            return nil, err
        }

        // Merge this path's manifests into combined map
        for name, manifest := range ms {
            combined[name] = manifest
        }
    }

    return combined, nil
}
