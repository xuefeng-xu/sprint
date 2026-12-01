package utils

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"log"
	"math"
	"time"

	"pianopir"
)

func paddedEntryByteCount(dim int) uint64 {
	// Reserve an entry tag after the vector data.
	base := uint64(dim)*4 + 8
	return (base + 31) / 32 * 32
}

func levelBatchSize(levelSize int, branch int, beamWidth int) uint64 {
	if levelSize <= 0 {
		return 2
	}
	if branch <= 0 {
		branch = 1
	}
	if beamWidth <= 0 {
		beamWidth = 1
	}

	want := beamWidth * branch
	if want < 1 {
		want = 1
	}
	if want > levelSize {
		want = levelSize
	}

	bs := uint64(want)
	if bs < 2 {
		bs = 2
	}
	if bs%2 != 0 {
		bs++
	}

	maxSafe := uint64(levelSize) * 2
	if bs > maxSafe {
		bs = maxSafe
		if bs < 2 {
			bs = 2
		}
		if bs%2 != 0 {
			bs--
			if bs < 2 {
				bs = 2
			}
		}
	}

	return bs
}

func packVectorToWords(vec []float32, entrySizeWords uint64) []uint64 {
	entryBytes := make([]byte, entrySizeWords*8)
	for j := 0; j < len(vec); j++ {
		binary.LittleEndian.PutUint32(entryBytes[j*4:], math.Float32bits(vec[j]))
	}
	words := make([]uint64, entrySizeWords)
	for w := uint64(0); w < entrySizeWords; w++ {
		words[w] = binary.LittleEndian.Uint64(entryBytes[w*8:])
	}
	return words
}

func DotPacked(words []uint64, xq []float32) float32 {
	sum := float32(0)
	for j := 0; j < len(xq); j++ {
		word := words[j/2]
		var v float32
		if j%2 == 0 {
			v = math.Float32frombits(uint32(word & 0xffffffff))
		} else {
			v = math.Float32frombits(uint32((word >> 32) & 0xffffffff))
		}
		sum += xq[j] * v
	}
	return sum
}

func BuildLevelBatchPIRs(xb [][]float32, indices [][]uint32, beamWidth int, cached int, pack bool) ([]*pianopir.SimpleBatchPianoPIR, uint64) {
	if len(xb) == 0 {
		log.Fatalf("empty base vectors")
	}
	dim := len(xb[0])
	entryByteCount := paddedEntryByteCount(dim)
	entrySizeWords := entryByteCount / 8

	levelPIRs := make([]*pianopir.SimpleBatchPianoPIR, len(indices))
	for lvl := 0; lvl < len(indices); lvl++ {
		if lvl < cached {
			levelPIRs[lvl] = nil
			continue
		}
		lvlCount := len(indices[lvl])
		if lvlCount == 0 {
			levelPIRs[lvl] = nil
			continue
		}
		branchFactor := 1
		if lvl > 0 {
			parentCount := len(indices[lvl-1])
			if parentCount == 0 || lvlCount%parentCount != 0 {
				log.Fatalf("level %d is not balanced: %d children, %d parents", lvl, lvlCount, parentCount)
			}
			branchFactor = lvlCount / parentCount
		}
		vectorsPerEntry := 1
		queryBranch := branchFactor
		if pack && lvl > 0 {
			vectorsPerEntry = branchFactor
			queryBranch = 1
		}
		entryCount := lvlCount / vectorsPerEntry
		batchSize := levelBatchSize(entryCount, queryBranch, beamWidth)
		partitionCount := batchSize / pianopir.RealQueryPerPartition
		partitionSize := (uint64(entryCount) + partitionCount - 1) / partitionCount
		// Pad partitions equally, with at least six entries for replacement hints.
		if partitionSize < 6 {
			partitionSize = 6
		}
		dbEntryCount := partitionCount * partitionSize

		rawDB := make([]uint64, dbEntryCount*uint64(vectorsPerEntry)*entrySizeWords)
		for pos := 0; pos < lvlCount; pos++ {
			globalIdx := indices[lvl][pos]
			vec := xb[globalIdx]
			packed := packVectorToWords(vec, entrySizeWords)
			copy(rawDB[uint64(pos)*entrySizeWords:uint64(pos+1)*entrySizeWords], packed)
		}
		// Entry tags distinguish silent PIR failures from valid zero vectors.
		dbEntryWords := uint64(vectorsPerEntry) * entrySizeWords
		for entry := uint64(0); entry < dbEntryCount; entry++ {
			rawDB[(entry+1)*dbEntryWords-1] = entry + 1
		}

		pir := pianopir.NewSimpleBatchPianoPIR(dbEntryCount, entryByteCount*uint64(vectorsPerEntry), batchSize, rawDB, 8)
		pir.Preprocessing()
		levelPIRs[lvl] = pir
	}

	return levelPIRs, entrySizeWords
}

func QueryLevelVectors(pir *pianopir.SimpleBatchPianoPIR, positions []uint32, vectorSizeWords uint64, serdes bool) (out [][]uint64, serverTime time.Duration, clientTime time.Duration, serdesTime time.Duration, onlineComm uint64, err error) {
	if len(positions) == 0 {
		return [][]uint64{}, 0, 0, 0, 0, nil
	}
	clientStart := time.Now()
	defer func() {
		clientTime += time.Since(clientStart)
	}()
	entryWords := pir.Config().DBEntrySize
	if vectorSizeWords == 0 || entryWords == 0 || entryWords%vectorSizeWords != 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid entry width %d for vector stride %d", entryWords, vectorSizeWords)
	}
	vectorsPerEntry := entryWords / vectorSizeWords
	batch := make([]uint64, 0, len(positions))
	var responsePositions []int
	if vectorsPerEntry == 1 {
		for _, pos := range positions {
			batch = append(batch, uint64(pos))
		}
	} else {
		entryPositions := make(map[uint64]int)
		responsePositions = make([]int, len(positions))
		for i, pos := range positions {
			entry := uint64(pos) / vectorsPerEntry
			responsePos, ok := entryPositions[entry]
			if !ok {
				responsePos = len(batch)
				entryPositions[entry] = responsePos
				batch = append(batch, entry)
			}
			responsePositions[i] = responsePos
		}
	}
	clientTime += time.Since(clientStart)
	var queryClientTime time.Duration
	var responses [][]uint64
	responses, serverTime, queryClientTime, serdesTime, onlineComm, err = queryBatchAll(pir, batch, serdes, func(round []uint64, entries [][]uint64) error {
		return validateVectorEntries(round, entries, entryWords)
	})
	clientStart = time.Now()
	clientTime += queryClientTime
	if err != nil {
		return nil, serverTime, clientTime, serdesTime, onlineComm, err
	}
	if len(responses) != len(batch) {
		return nil, serverTime, clientTime, serdesTime, onlineComm, fmt.Errorf("response length mismatch: got %d want %d", len(responses), len(batch))
	}
	for _, response := range responses {
		if uint64(len(response)) < entryWords {
			return nil, serverTime, clientTime, serdesTime, onlineComm, fmt.Errorf("response too small: got %d words want %d", len(response), entryWords)
		}
	}
	if vectorsPerEntry == 1 {
		return responses, serverTime, clientTime, serdesTime, onlineComm, nil
	}
	out = make([][]uint64, len(positions))
	for i, pos := range positions {
		response := responses[responsePositions[i]]
		start := (uint64(pos) % vectorsPerEntry) * vectorSizeWords
		out[i] = response[start : start+vectorSizeWords]
	}
	return out, serverTime, clientTime, serdesTime, onlineComm, nil
}

func validateVectorEntries(batch []uint64, entries [][]uint64, entryWords uint64) error {
	if len(entries) != len(batch) {
		return fmt.Errorf("PIR response length mismatch: got %d want %d", len(entries), len(batch))
	}
	for i, entry := range entries {
		if uint64(len(entry)) != entryWords || entryWords == 0 {
			return fmt.Errorf("PIR entry %d has %d words, want %d", batch[i], len(entry), entryWords)
		}
		if tag := entry[entryWords-1]; tag != batch[i]+1 {
			return fmt.Errorf("PIR entry %d has invalid tag %d, want %d", batch[i], tag, batch[i]+1)
		}
	}
	return nil
}

func QueryBatchAll(pir *pianopir.SimpleBatchPianoPIR, batch []uint64, serdes bool) ([][]uint64, time.Duration, time.Duration, time.Duration, uint64, error) {
	return queryBatchAll(pir, batch, serdes, nil)
}

func queryBatchAll(pir *pianopir.SimpleBatchPianoPIR, batch []uint64, serdes bool, validate func([]uint64, [][]uint64) error) (out [][]uint64, serverTime time.Duration, clientTime time.Duration, serdesTime time.Duration, onlineComm uint64, err error) {
	if len(batch) == 0 {
		return [][]uint64{}, 0, 0, 0, 0, nil
	}
	clientStart := time.Now()
	defer func() {
		clientTime += time.Since(clientStart)
	}()

	cfg := pir.Config()
	if cfg.BatchSize == 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid BatchPIR config (BatchSize=0): %+v", cfg)
	}
	if cfg.DBSize == 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid BatchPIR config (DBSize=0): %+v", cfg)
	}

	out = make([][]uint64, len(batch))

	if cfg.PartitionNum == 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid BatchPIR config (PartitionNum=0): %+v", cfg)
	}
	if cfg.PartitionSize == 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid BatchPIR config (PartitionSize=0): %+v", cfg)
	}
	if cfg.BatchSize < cfg.PartitionNum {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid BatchPIR config (BatchSize < PartitionNum): %+v", cfg)
	}

	servedPerPartition := int(cfg.BatchSize / cfg.PartitionNum)
	if servedPerPartition <= 0 {
		return nil, 0, 0, 0, 0, fmt.Errorf("invalid BatchPIR derived servedPerPartition=%d: %+v", servedPerPartition, cfg)
	}

	positionsByIdx := make(map[uint64][]int, len(batch))
	for pos, idx := range batch {
		if idx >= cfg.DBSize {
			return nil, 0, 0, 0, 0, fmt.Errorf("batch index out of range: idx=%d DBSize=%d", idx, cfg.DBSize)
		}
		positionsByIdx[idx] = append(positionsByIdx[idx], pos)
	}

	pendingByPartition := make([][]uint64, cfg.PartitionNum)
	pendingAdded := make(map[uint64]bool, len(positionsByIdx))
	for _, idx := range batch {
		if pendingAdded[idx] {
			continue
		}
		pendingAdded[idx] = true
		partitionIdx := idx / cfg.PartitionSize
		if partitionIdx >= cfg.PartitionNum {
			return nil, 0, 0, 0, 0, fmt.Errorf("computed partition out of range: idx=%d partitionIdx=%d PartitionNum=%d PartitionSize=%d", idx, partitionIdx, cfg.PartitionNum, cfg.PartitionSize)
		}
		pendingByPartition[partitionIdx] = append(pendingByPartition[partitionIdx], idx)
	}

	done := make(map[uint64]bool, len(positionsByIdx))
	pendingCount := len(positionsByIdx)

	for pendingCount > 0 {
		round := make([]uint64, 0, cfg.BatchSize)

		for part := uint64(0); part < cfg.PartitionNum; part++ {
			filler := part * cfg.PartitionSize
			if filler >= cfg.DBSize {
				filler = cfg.DBSize - 1
			}

			picked := 0
			for picked < servedPerPartition && len(pendingByPartition[part]) > 0 {
				idx := pendingByPartition[part][0]
				pendingByPartition[part] = pendingByPartition[part][1:]
				if done[idx] {
					continue
				}
				round = append(round, idx)
				picked++
			}
			for picked < servedPerPartition {
				round = append(round, filler)
				picked++
			}
		}

		if uint64(len(round)) < cfg.BatchSize {
			extra := int(cfg.BatchSize) - len(round)
			for i := 0; i < extra; i++ {
				round = append(round, 0)
			}
		}

		if uint64(len(round)) != cfg.BatchSize {
			return nil, serverTime, clientTime, serdesTime, onlineComm, fmt.Errorf("internal error: constructed round of size %d want %d", len(round), cfg.BatchSize)
		}

		clientTime += time.Since(clientStart)
		var responses [][]uint64
		for attempt := 0; attempt < 5; attempt++ {
			var onlineElapsed, attemptSerdesTime time.Duration
			var attemptComm uint64
			responses, onlineElapsed, attemptSerdesTime, attemptComm, err = queryBatchWithSerdes(pir, round, serdes)
			var validationTime time.Duration
			if err == nil && validate != nil {
				validationStart := time.Now()
				err = validate(round, responses)
				validationTime = time.Since(validationStart)
			}
			if err == nil {
				serverTime += onlineElapsed
				onlineComm += attemptComm
				clientTime += validationTime
				serdesTime += attemptSerdesTime
				break
			}

			pir.Preprocessing()
		}
		clientStart = time.Now()
		if err != nil {
			return nil, serverTime, clientTime, serdesTime, onlineComm, err
		}
		if len(responses) != len(round) {
			return nil, serverTime, clientTime, serdesTime, onlineComm, fmt.Errorf("BatchPIR.Query response length mismatch: got %d want %d", len(responses), len(round))
		}

		for i, idx := range round {
			posList, ok := positionsByIdx[idx]
			if !ok {
				continue
			}
			if done[idx] {
				continue
			}
			done[idx] = true
			pendingCount--
			for _, pos := range posList {
				out[pos] = responses[i]
			}
		}

		if pir.FinishedBatchNum+10 >= pir.SupportBatchNum {
			clientTime += time.Since(clientStart)
			pir.Preprocessing()
			clientStart = time.Now()
		}
	}

	return out, serverTime, clientTime, serdesTime, onlineComm, nil
}

func queryBatchWithSerdes(pir *pianopir.SimpleBatchPianoPIR, batch []uint64, serdes bool) (responses [][]uint64, serverTime time.Duration, serdesTime time.Duration, onlineComm uint64, err error) {
	if serdes {
		start := time.Now()
		batch, err = roundTripBatchRequest(batch)
		serdesTime += time.Since(start)
		if err != nil {
			return nil, 0, serdesTime, 0, fmt.Errorf("serialize/deserialize batch request: %w", err)
		}
	}
	start := time.Now()
	responses, err = pir.Query(batch)
	serverTime = time.Since(start)
	onlineComm = pir.CommCostPerBatchOnline()
	if err != nil {
		return nil, serverTime, serdesTime, onlineComm, err
	}
	if serdes {
		start := time.Now()
		responses, err = roundTripBatchResponse(responses)
		serdesTime += time.Since(start)
		if err != nil {
			return nil, serverTime, serdesTime, onlineComm, fmt.Errorf("serialize/deserialize batch response: %w", err)
		}
	}
	return responses, serverTime, serdesTime, onlineComm, nil
}

func roundTripBatchRequest(batch []uint64) ([]uint64, error) {
	var buf bytes.Buffer
	if err := binary.Write(&buf, binary.LittleEndian, batch); err != nil {
		return nil, err
	}
	decoded := make([]uint64, len(batch))
	if err := binary.Read(&buf, binary.LittleEndian, decoded); err != nil {
		return nil, err
	}
	return decoded, nil
}

func roundTripBatchResponse(responses [][]uint64) ([][]uint64, error) {
	var buf bytes.Buffer
	for _, response := range responses {
		if err := binary.Write(&buf, binary.LittleEndian, response); err != nil {
			return nil, err
		}
	}
	decoded := make([][]uint64, len(responses))
	for i, response := range responses {
		decoded[i] = make([]uint64, len(response))
		if err := binary.Read(&buf, binary.LittleEndian, decoded[i]); err != nil {
			return nil, err
		}
	}
	return decoded, nil
}
