package main

import (
	"log"
	"math"
	"sort"
	"time"

	"pianopir"
	"sprint/go/utils"
)

func main() {
	config := utils.ParseFlags(true)
	xb := utils.LoadBase(config.Dataset)
	xq := utils.LoadQuery(config.Dataset)
	gt := utils.LoadGroundtruth(config.Dataset)
	indices := utils.LoadIndices(config.Dataset, config.N0, config.Branch)
	levelPIRs, entrySizeWords := utils.BuildLevelBatchPIRs(xb, indices, config.BeamWidth, config.Cached, config.Pack == 1)

	if len(xq) == 0 {
		log.Fatalf("no queries loaded for dataset %s", config.Dataset)
	}
	bsize := *config.BatchSize
	if bsize <= 0 {
		bsize = len(xq)
	}
	numBatches := int(math.Ceil(float64(len(xq)) / float64(bsize)))
	totalServerTime := time.Duration(0)
	totalClientTime := time.Duration(0)
	totalSerdesTime := time.Duration(0)
	var totalOnlineComm uint64
	results := make([][]uint32, 0, len(xq))
	for b := 0; b < numBatches; b++ {
		start := b * bsize
		end := (b + 1) * bsize
		if end > len(xq) {
			end = len(xq)
		}
		resultsBatch, serverTime, clientTime, serdesTime, onlineComm := searchBatchQueries(xq[start:end], xb, indices, config.BeamWidth, config.Cached, 10, levelPIRs, entrySizeWords, config.Serdes == 1)
		totalServerTime += serverTime
		totalClientTime += clientTime
		totalSerdesTime += serdesTime
		totalOnlineComm += onlineComm
		results = append(results, resultsBatch...)
	}
	meanServerTime := totalServerTime.Seconds() / float64(numBatches)
	meanClientTime := totalClientTime.Seconds() / float64(numBatches)
	meanSerdesTime := totalSerdesTime.Seconds() / float64(numBatches)
	meanOnlineComm := float64(totalOnlineComm) / float64(numBatches)
	config.Report(results, gt, meanServerTime, meanClientTime, meanSerdesTime, meanOnlineComm)
}

func searchBatchQueries(xq [][]float32, xb [][]float32, indices [][]uint32, beamWidth int, cached int, k int, levelPIRs []*pianopir.SimpleBatchPianoPIR, entrySizeWords uint64, serdes bool) ([][]uint32, time.Duration, time.Duration, time.Duration, uint64) {
	batchSize := len(xq)
	if batchSize == 0 {
		return [][]uint32{}, 0, 0, 0, 0
	}
	clientStart := time.Now()
	var serverTime, clientTime, serdesTime time.Duration
	var onlineComm uint64

	topkCand := make([]*utils.TopK, batchSize)
	for i := 0; i < batchSize; i++ {
		topkCand[i] = utils.NewTopK(k)
	}

	candPos := make([]uint32, 0)

	for lvl, indicesLvl := range indices {
		distRows := make([][]float32, batchSize)
		for j := 0; j < batchSize; j++ {
			distRows[j] = make([]float32, len(indicesLvl))
		}

		if lvl < cached {
			for col, globalIdx := range indicesLvl {
				vec := xb[globalIdx]
				for q := 0; q < batchSize; q++ {
					var dist float32
					for d := 0; d < len(xq[q]); d++ {
						dist += xq[q][d] * vec[d]
					}
					distRows[q][col] = dist
				}
			}
		} else {
			if len(candPos) == 0 {
				log.Fatalf("non-cached level %d but candPos is empty", lvl)
			}
			if lvl == 0 {
				log.Fatalf("non-cached level cannot be 0")
			}

			branchFactor := len(indicesLvl) / len(indices[lvl-1])
			if branchFactor <= 0 {
				log.Fatalf("invalid branchFactor at level %d", lvl)
			}

			localIdx := make([]uint32, 0, len(candPos)*branchFactor)
			for _, p := range candPos {
				start := int(p) * branchFactor
				for off := 0; off < branchFactor; off++ {
					localIdx = append(localIdx, uint32(start+off))
				}
			}

			pir := (*pianopir.SimpleBatchPianoPIR)(nil)
			if lvl < len(levelPIRs) {
				pir = levelPIRs[lvl]
			}
			if pir == nil {
				log.Fatalf("missing PIR instance for level %d (cached=%d)", lvl, cached)
			}

			clientTime += time.Since(clientStart)
			responses, pirServerTime, pirClientTime, pirSerdesTime, pirComm, err := utils.QueryLevelVectors(pir, localIdx, entrySizeWords, serdes)
			clientStart = time.Now()
			serverTime += pirServerTime
			clientTime += pirClientTime
			serdesTime += pirSerdesTime
			onlineComm += pirComm
			if err != nil {
				log.Fatalf("PIR vector query(level=%d, n=%d) failed: %v", lvl, len(localIdx), err)
			}

			for col := range responses {
				for q := 0; q < batchSize; q++ {
					distRows[q][col] = utils.DotPacked(responses[col], xq[q])
				}
			}

			idxMatrix := make([][]uint32, batchSize)
			for q := 0; q < batchSize; q++ {
				order := make([]uint32, len(localIdx))
				for i := range order {
					order[i] = uint32(i)
				}
				sort.Slice(order, func(i, j int) bool {
					return distRows[q][order[i]] > distRows[q][order[j]]
				})
				idxMatrix[q] = order

				for _, colIdx := range idxMatrix[q] {
					globalIdx := indicesLvl[localIdx[colIdx]]
					topkCand[q].Insert(distRows[q][colIdx], globalIdx)
				}
			}

			if lvl < len(indices)-1 {
				topkAll := utils.NewTopK(beamWidth)
				for col := 0; col < len(localIdx); col++ {
					maxDist := float32(math.Inf(-1))
					for q := 0; q < batchSize; q++ {
						if distRows[q][col] > maxDist {
							maxDist = distRows[q][col]
						}
					}
					topkAll.Insert(maxDist, localIdx[col])
				}
				candPos = topkAll.GetTopKIndices()
			}
		}

		if lvl < cached {
			for q := 0; q < batchSize; q++ {
				order := make([]uint32, len(indicesLvl))
				for i := range order {
					order[i] = uint32(i)
				}
				sort.Slice(order, func(i, j int) bool {
					return distRows[q][order[i]] > distRows[q][order[j]]
				})

				for _, idx := range order {
					topkCand[q].Insert(distRows[q][idx], indicesLvl[idx])
				}
			}

			if lvl < len(indices)-1 {
				topkAll := utils.NewTopK(beamWidth)
				for col := uint32(0); col < uint32(len(indicesLvl)); col++ {
					maxDist := float32(math.Inf(-1))
					for q := 0; q < batchSize; q++ {
						if distRows[q][col] > maxDist {
							maxDist = distRows[q][col]
						}
					}
					topkAll.Insert(maxDist, col)
				}
				candPos = topkAll.GetTopKIndices()
			}
		}

		if lvl < len(indices)-1 && beamWidth > 0 && len(candPos) > beamWidth {
			candPos = candPos[:beamWidth]
		}
	}

	results := make([][]uint32, batchSize)
	for i := 0; i < batchSize; i++ {
		results[i] = topkCand[i].GetTopKIndices()
	}

	clientTime += time.Since(clientStart)
	return results, serverTime, clientTime, serdesTime, onlineComm
}
