package kjarni

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

// The scikit-learn 1.10 clusters in tests/golden/cluster.json, from
// scripts/references/cluster.py; the Rust tests hold to the same file.
type clusterGolden struct {
	Vectors     [][]float32 `json:"vectors"`
	ByThreshold []struct {
		Threshold float32         `json:"threshold"`
		Clusters  []goldenCluster `json:"clusters"`
	} `json:"by_threshold"`
	ByCount []struct {
		Count    int             `json:"count"`
		Clusters []goldenCluster `json:"clusters"`
	} `json:"by_count"`
}

type goldenCluster struct {
	Members        []int `json:"members"`
	Representative int   `json:"representative"`
}

func loadClusterGolden(t *testing.T) clusterGolden {
	t.Helper()
	dir, _ := filepath.Abs(".")
	for {
		p := filepath.Join(dir, "tests", "golden", "cluster.json")
		if b, err := os.ReadFile(p); err == nil {
			var g clusterGolden
			if err := json.Unmarshal(b, &g); err != nil {
				t.Fatal(err)
			}
			return g
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Skip("not inside the Kjarni repo, so tests/golden/cluster.json is not available")
		}
		dir = parent
	}
}

func asClusters(g []goldenCluster) []Cluster {
	out := make([]Cluster, len(g))
	for i, c := range g {
		out[i] = Cluster{Members: c.Members, Representative: c.Representative}
	}
	return out
}

func TestClusterByDistanceMatchesScikitLearn(t *testing.T) {
	g := loadClusterGolden(t)
	for _, c := range g.ByThreshold {
		got, err := ClusterByDistance(g.Vectors, c.Threshold)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, asClusters(c.Clusters)) {
			t.Errorf("distance %v: got %v, want %v", c.Threshold, got, c.Clusters)
		}
	}
}

func TestClusterByCountMatchesScikitLearn(t *testing.T) {
	g := loadClusterGolden(t)
	for _, c := range g.ByCount {
		got, err := ClusterByCount(g.Vectors, c.Count)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, asClusters(c.Clusters)) {
			t.Errorf("count %d: got %v, want %v", c.Count, got, c.Clusters)
		}
	}
}

func TestClusterBadInput(t *testing.T) {
	got, err := ClusterByDistance(nil, 0.3)
	if err != nil || len(got) != 0 {
		t.Fatalf("no vectors: %v, %v", got, err)
	}
	var ke *KjarniError
	if _, err := ClusterByDistance([][]float32{{1, 0}, {0, 0}}, 0.3); !errors.As(err, &ke) || !strings.Contains(ke.Message, "no direction") {
		t.Errorf("a zero vector: %v", err)
	}
	if _, err := ClusterByCount([][]float32{{1, 0}}, 2); !errors.As(err, &ke) || !strings.Contains(ke.Message, "number of clusters") {
		t.Errorf("too many clusters: %v", err)
	}
	if _, err := ClusterByDistance([][]float32{{1, 0}, {1}}, 0.3); err == nil {
		t.Error("ragged vectors were accepted")
	}
	if _, err := ClusterByDistance([][]float32{{1, 0}}, 0); err == nil {
		t.Error("distance 0 was accepted")
	}
}
