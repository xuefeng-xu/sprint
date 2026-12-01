package main

import (
	"log"
	"time"

	"pianopir"
	"sprint/go/utils"
)

func main() {
	config := utils.ParseFlags(false)
	xb := utils.LoadBase(config.Dataset)
	xq := utils.LoadQuery(config.Dataset)
	gt := utils.LoadGroundtruth(config.Dataset)
	indices := utils.LoadIndices(config.Dataset, config.N0, config.Branch)
	levelPIRs, entrySizeWords := utils.BuildLevelBatchPIRs(xb, indices, config.BeamWidth, config.Cached, config.Pack == 1)

	results, totalServerTime, totalClientTime, totalSerdesTime, totalOnlineComm := searchAllQueries(xq, xb, indices, config.BeamWidth, config.Cached, 10, levelPIRs, entrySizeWords, config.Serdes == 1)
	meanServerTime, meanClientTime, meanSerdesTime := 0.0, 0.0, 0.0
	meanOnlineComm := 0.0
	if len(xq) > 0 {
		meanServerTime = totalServerTime.Seconds() / float64(len(xq))
		meanClientTime = totalClientTime.Seconds() / float64(len(xq))
		meanSerdesTime = totalSerdesTime.Seconds() / float64(len(xq))
		meanOnlineComm = float64(totalOnlineComm) / float64(len(xq))
	}
	config.Report(results, gt, meanServerTime, meanClientTime, meanSerdesTime, meanOnlineComm)
}

func searchPerQuery(xq []float32, xb [][]float32, indices [][]uint32, beamWidth int, cached int, k int, levelPIRs []*pianopir.SimpleBatchPianoPIR, entrySizeWords uint64, serdes bool) ([]uint32, time.Duration, time.Duration, time.Duration, uint64) {
	clientStart := time.Now()
	var serverTime, clientTime, serdesTime time.Duration
	var onlineComm uint64
	topkCand := utils.NewTopK(k)

	var candPos []uint32

	for i, indicesI := range indices {
		var distI []float32
		var idxI []uint32
		var distCand []float32

		if i < cached {
			distI = make([]float32, len(indicesI))
			for j := range indicesI {
				dist := float32(0)
				vec := xb[indicesI[j]]
				for d := 0; d < len(xq); d++ {
					dist += xq[d] * vec[d]
				}
				distI[j] = dist
			}

			idxI = make([]uint32, len(indicesI))
			for j := range indicesI {
				idxI[j] = uint32(j)
			}

			for j := 0; j < len(idxI)-1; j++ {
				for jj := j + 1; jj < len(idxI); jj++ {
					if distI[idxI[jj]] > distI[idxI[j]] {
						idxI[j], idxI[jj] = idxI[jj], idxI[j]
					}
				}
			}
			distCand = make([]float32, len(idxI))
			for j := range idxI {
				distCand[j] = distI[idxI[j]]
			}
		} else {
			if len(candPos) == 0 {
				log.Fatalf("non-cached level %d but candPos is empty", i)
			}
			if i == 0 {
				log.Fatalf("non-cached level cannot be 0")
			}
			branchFactor := len(indicesI) / len(indices[i-1])
			if branchFactor <= 0 {
				log.Fatalf("invalid branchFactor at level %d", i)
			}

			idxI = make([]uint32, 0, len(candPos)*branchFactor)
			for _, p := range candPos {
				start := int(p) * branchFactor
				for off := 0; off < branchFactor; off++ {
					idxI = append(idxI, uint32(start+off))
				}
			}

			pir := (*pianopir.SimpleBatchPianoPIR)(nil)
			if i < len(levelPIRs) {
				pir = levelPIRs[i]
			}
			if pir == nil {
				log.Fatalf("missing PIR instance for level %d (cached=%d)", i, cached)
			}

			distI = make([]float32, len(idxI))

			clientTime += time.Since(clientStart)
			responses, pirServerTime, pirClientTime, pirSerdesTime, pirComm, err := utils.QueryLevelVectors(pir, idxI, entrySizeWords, serdes)
			clientStart = time.Now()
			serverTime += pirServerTime
			clientTime += pirClientTime
			serdesTime += pirSerdesTime
			onlineComm += pirComm
			if err != nil {
				log.Fatalf("PIR vector query(level=%d, n=%d) failed: %v", i, len(idxI), err)
			}
			for j := range responses {
				distI[j] = utils.DotPacked(responses[j], xq)
			}
			for j := 0; j < len(idxI)-1; j++ {
				for jj := j + 1; jj < len(idxI); jj++ {
					if distI[jj] > distI[j] {
						distI[j], distI[jj] = distI[jj], distI[j]
						idxI[j], idxI[jj] = idxI[jj], idxI[j]
					}
				}
			}
			distCand = distI
		}

		if beamWidth > 0 && len(idxI) > beamWidth {
			candPos = idxI[:beamWidth]
		} else {
			candPos = idxI
		}

		for j := uint32(0); j < uint32(len(idxI)); j++ {
			globalIdx := indicesI[idxI[j]]
			dist := distCand[j]
			topkCand.Insert(dist, globalIdx)
		}

	}
	results := topkCand.GetTopKIndices()
	clientTime += time.Since(clientStart)
	return results, serverTime, clientTime, serdesTime, onlineComm
}

func searchAllQueries(xq [][]float32, xb [][]float32, indices [][]uint32, beamWidth int, cached int, k int, levelPIRs []*pianopir.SimpleBatchPianoPIR, entrySizeWords uint64, serdes bool) ([][]uint32, time.Duration, time.Duration, time.Duration, uint64) {
	results := make([][]uint32, 0, len(xq))
	var totalServerTime, totalClientTime, totalSerdesTime time.Duration
	var totalOnlineComm uint64
	for _, xqI := range xq {
		res, serverTime, clientTime, serdesTime, onlineComm := searchPerQuery(xqI, xb, indices, beamWidth, cached, k, levelPIRs, entrySizeWords, serdes)
		totalServerTime += serverTime
		totalClientTime += clientTime
		totalSerdesTime += serdesTime
		totalOnlineComm += onlineComm
		results = append(results, res)
	}
	return results, totalServerTime, totalClientTime, totalSerdesTime, totalOnlineComm
}
