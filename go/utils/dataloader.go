package utils

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"

	"github.com/kshard/fvecs"
)

func getDatasetPath(dataset string) string {
	return filepath.Join(getProjectRoot(), "dataset", dataset)
}

func runPython(args ...string) error {
	python := os.Getenv("PYTHON")
	if python == "" {
		python = "python"
	}
	cmd := exec.Command(python, args...)
	cmd.Dir = getProjectRoot()
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("run %s from %s (requires the project's Python dependencies): %w", python, cmd.Dir, err)
	}
	return nil
}

func openDatasetFile(dataset, filePath string) (*os.File, error) {
	f, err := os.Open(filePath)
	if !os.IsNotExist(err) {
		return f, err
	}

	err = runPython("-c", `import sys
from py.utils.dataloader import load_base, load_query, load_groundtruth
dataset = sys.argv[1]
load_base(dataset)
load_query(dataset)
load_groundtruth(dataset)
`, dataset)
	if err != nil {
		return nil, fmt.Errorf("prepare dataset %q for missing file %s: %w", dataset, filePath, err)
	}
	return os.Open(filePath)
}

func LoadFvecs(dataset string, ftype string) [][]float32 {
	datasetDir := getDatasetPath(dataset)
	filename := dataset + "_" + ftype + ".fvecs"
	filePath := filepath.Join(datasetDir, filename)

	r, err := openDatasetFile(dataset, filePath)
	if err != nil {
		panic(err)
	}
	defer r.Close()

	var data [][]float32

	d := fvecs.NewDecoder[float32](r)

	for {
		v, err := d.Read()
		if err != nil {
			break
		}
		data = append(data, v)
	}

	return data
}

func LoadIvecs(dataset string, ftype string) [][]uint32 {
	datasetDir := getDatasetPath(dataset)
	filename := dataset + "_" + ftype + ".ivecs"
	filePath := filepath.Join(datasetDir, filename)

	r, err := openDatasetFile(dataset, filePath)
	if err != nil {
		panic(err)
	}
	defer r.Close()

	var data [][]uint32

	d := fvecs.NewDecoder[uint32](r)

	for {
		v, err := d.Read()
		if err != nil {
			break
		}
		data = append(data, v)
	}

	return data
}

func LoadBase(dataset string) [][]float32 {
	return LoadFvecs(dataset, "base")
}

func LoadQuery(dataset string) [][]float32 {
	return LoadFvecs(dataset, "query")
}

func LoadGroundtruth(dataset string) [][]uint32 {
	return LoadIvecs(dataset, "gt_ip_k_100")
}

func LoadIndices(dataset string, n0 int, branch int) [][]uint32 {
	datasetDir := getDatasetPath(dataset)
	indiceDir := filepath.Join(datasetDir, "indices")

	filename := "n0_" + strconv.Itoa(n0) + "_branch_" + strconv.Itoa(branch) + ".json"
	filePath := filepath.Join(indiceDir, filename)
	data, err := os.ReadFile(filePath)
	if os.IsNotExist(err) {
		err = runPython("-m", "py.index", "--dataset", dataset, "--n0", strconv.Itoa(n0), "--branch", strconv.Itoa(branch))
		if err != nil {
			panic(fmt.Errorf("build missing index %s: %w", filePath, err))
		}
		data, err = os.ReadFile(filePath)
	}
	if err != nil {
		panic(err)
	}

	var indices [][]uint32
	err = json.Unmarshal(data, &indices)
	if err != nil {
		panic(err)
	}

	return indices
}
