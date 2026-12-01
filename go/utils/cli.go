package utils

import (
	"encoding/json"
	"flag"
	"log"
	"os"
	"path/filepath"
	"runtime"
)

type Config struct {
	Dataset   string
	N0        int
	Branch    int
	BeamWidth int
	Cached    int
	Serdes    int
	Pack      int
	BatchSize *int
}

type searchResult struct {
	N0         int     `json:"n0"`
	Branch     int     `json:"branch"`
	BeamWidth  int     `json:"beamw"`
	Cached     int     `json:"cached"`
	Serdes     int     `json:"serdes"`
	Pack       int     `json:"pack"`
	BatchSize  *int    `json:"batchsize,omitempty"`
	Recall10   float64 `json:"recall@10"`
	ServerTime float64 `json:"server-time-s"`
	ClientTime float64 `json:"client-time-s"`
	SerdesTime float64 `json:"serdes-time-s"`
	OnlineComm float64 `json:"online-comm-B"`
}

func ParseFlags(isBatch bool) Config {
	var config Config
	flag.StringVar(&config.Dataset, "dataset", "cifar60k", "Dataset name")
	flag.IntVar(&config.N0, "n0", 100, "N0 parameter")
	flag.IntVar(&config.Branch, "branch", 2, "Branch parameter")
	beamDescription := "Beam width for search (number of PIR batch queries)"
	if isBatch {
		beamDescription = "Beam width for batch search"
	}
	flag.IntVar(&config.BeamWidth, "beamw", 1, beamDescription)
	flag.IntVar(&config.Cached, "cached", 1, "Cached index depth")
	flag.IntVar(&config.Serdes, "serdes", 0, "Serialize/deserialize PIR batch API requests and responses (0=off, 1=on)")
	flag.IntVar(&config.Pack, "pack", 1, "Pack sibling vectors into one PIR entry (0=off, 1=on)")
	if isBatch {
		config.BatchSize = flag.Int("batchsize", 10, "Batch size for search")
	}
	flag.Parse()
	if config.Serdes != 0 && config.Serdes != 1 {
		log.Fatal("serdes must be 0 or 1")
	}
	if config.Pack != 0 && config.Pack != 1 {
		log.Fatal("pack must be 0 or 1")
	}
	return config
}

func (config Config) Report(results [][]uint32, groundtruth [][]uint32, meanServerTime float64, meanClientTime float64, meanSerdesTime float64, meanOnlineComm float64) {
	recall10 := MeanNRecallAtK(results, groundtruth, 10, 10)
	filename := "pir.jsonl"
	if config.BatchSize != nil {
		filename = "batch.jsonl"
	}
	result := searchResult{
		N0:         config.N0,
		Branch:     config.Branch,
		BeamWidth:  config.BeamWidth,
		Cached:     config.Cached,
		Serdes:     config.Serdes,
		Pack:       config.Pack,
		BatchSize:  config.BatchSize,
		Recall10:   recall10,
		ServerTime: meanServerTime,
		ClientTime: meanClientTime,
		SerdesTime: meanSerdesTime,
		OnlineComm: meanOnlineComm,
	}
	if err := saveResults(config.Dataset, filename, result); err != nil {
		log.Fatalf("Error saving results: %v", err)
	}
}

func getProjectRoot() string {
	_, filename, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(filename), "..", "..")
}

func saveResults(dataset string, filename string, result searchResult) error {
	resultDir := filepath.Join(getProjectRoot(), "result", dataset)
	if err := os.MkdirAll(resultDir, 0755); err != nil {
		return err
	}
	jsonBytes, err := json.Marshal(result)
	if err != nil {
		return err
	}
	f, err := os.OpenFile(filepath.Join(resultDir, filename), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0644)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(append(jsonBytes, '\n'))
	return err
}
