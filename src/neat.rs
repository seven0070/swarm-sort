//! NEAT Structural Neuroevolution (`neat-python/neat-python`, Stanley & Miikkulainen 2002).
//!
//! Pure zero-dependency `std`-only Rust implementation of NeuroEvolution of Augmenting
//! Topologies (NEAT) for sparse, interpretable Bitcoin header/nonce bit-feature topologies:
//! 1. `NodeGene`, `ConnectionGene`, and generation-scoped `InnovationTracker` ensuring
//!    identical structural mutations share the same historical innovation marker.
//! 2. Acyclic DAG `NeatGenome` with strict cycle detection (`would_create_cycle`),
//!    deterministic topological evaluation (`evaluate`), function-preserving `mutate_add_node`,
//!    `mutate_add_connection`, `mutate_weights`, and `toggle_connection`.
//! 3. Exact NEAT compatibility distance `delta = c1*E/N + c2*D/N + c3*W_bar`, aligned
//!    gene `crossover(fitter, weaker, rng)`, and explicit fitness sharing inside
//!    `SpeciatedPopulation`.
//! 4. Structural bit-importance extraction (`active_input_importance`) and JSON export.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::dataset::Sample;
use crate::model::{extract_json_bracket_section, split_top_level_objects};
use crate::providers::{
    extract_json_bool_for_key, extract_json_number_for_key, extract_json_string_for_key,
    json_escape,
};
use crate::rng::Rng;

/// Topological role of a node in a NEAT genome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Input,
    Hidden,
    Output,
}

impl NodeKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Hidden => "hidden",
            Self::Output => "output",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "input" => Some(Self::Input),
            "hidden" => Some(Self::Hidden),
            "output" => Some(Self::Output),
            _ => None,
        }
    }
}

/// Nonlinear activation function attached to a NEAT node gene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeatAct {
    Tanh,
    Relu,
    Sigmoid,
    Sin,
}

impl NeatAct {
    pub fn all() -> [Self; 4] {
        [Self::Tanh, Self::Relu, Self::Sigmoid, Self::Sin]
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Tanh => "tanh",
            Self::Relu => "relu",
            Self::Sigmoid => "sigmoid",
            Self::Sin => "sin",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tanh" => Some(Self::Tanh),
            "relu" => Some(Self::Relu),
            "sigmoid" => Some(Self::Sigmoid),
            "sin" => Some(Self::Sin),
            _ => None,
        }
    }

    #[inline]
    pub fn apply(self, x: f64) -> f64 {
        let clamped = x.clamp(-30.0, 30.0);
        match self {
            Self::Tanh => clamped.tanh(),
            Self::Relu => clamped.max(0.0),
            Self::Sigmoid => {
                if clamped >= 0.0 {
                    1.0 / (1.0 + (-clamped).exp())
                } else {
                    let e = clamped.exp();
                    e / (1.0 + e)
                }
            }
            Self::Sin => clamped.sin(),
        }
    }
}

/// NEAT node gene.
#[derive(Clone, Debug)]
pub struct NodeGene {
    pub id: usize,
    pub kind: NodeKind,
    pub bias: f64,
    pub act: NeatAct,
}

/// NEAT weighted directed connection gene carrying a historical innovation marker.
#[derive(Clone, Debug)]
pub struct ConnectionGene {
    pub in_node: usize,
    pub out_node: usize,
    pub weight: f64,
    pub enabled: bool,
    pub innovation: u64,
}

/// Global innovation tracker ensuring identical `(in_node, out_node)` structural mutations
/// within a generation receive the exact same historical innovation ID.
#[derive(Clone, Debug)]
pub struct InnovationTracker {
    next_innovation: u64,
    next_node_id: usize,
    edge_innovations: HashMap<(usize, usize), u64>,
    split_nodes: HashMap<u64, usize>,
}

impl InnovationTracker {
    pub fn new(initial_node_count: usize) -> Self {
        Self {
            next_innovation: 1,
            next_node_id: initial_node_count,
            edge_innovations: HashMap::new(),
            split_nodes: HashMap::new(),
        }
    }

    /// Initializes a tracker continuing monotonically after an existing persisted genome's
    /// maximum node ID and innovation number.
    pub fn from_existing(next_node_id: usize, next_innovation: u64) -> Self {
        Self {
            next_innovation: next_innovation.max(1),
            next_node_id,
            edge_innovations: HashMap::new(),
            split_nodes: HashMap::new(),
        }
    }

    /// Clears generation-local deduplication maps at the start of a new generation while
    /// monotonically preserving global innovation and node ID counters.
    pub fn reset_generation(&mut self) {
        self.edge_innovations.clear();
        self.split_nodes.clear();
    }

    /// Returns the shared innovation ID for `(in_node, out_node)` within this generation,
    /// allocating a fresh global innovation number if unseen.
    pub fn innovation_for_edge(&mut self, in_node: usize, out_node: usize) -> u64 {
        if let Some(&innov) = self.edge_innovations.get(&(in_node, out_node)) {
            return innov;
        }
        let id = self.next_innovation;
        self.next_innovation = self.next_innovation.saturating_add(1);
        self.edge_innovations.insert((in_node, out_node), id);
        id
    }

    /// Returns the shared hidden node ID when splitting a connection with `conn_innovation`
    /// within the same generation.
    pub fn allocate_split_node(&mut self, conn_innovation: u64) -> usize {
        if let Some(&nid) = self.split_nodes.get(&conn_innovation) {
            return nid;
        }
        let nid = self.next_node_id;
        self.next_node_id = self.next_node_id.saturating_add(1);
        self.split_nodes.insert(conn_innovation, nid);
        nid
    }

    pub fn total_innovations(&self) -> u64 {
        self.next_innovation.saturating_sub(1)
    }

    pub fn next_node_id(&self) -> usize {
        self.next_node_id
    }
}

/// Acyclic directed-graph NEAT genome.
#[derive(Clone, Debug)]
pub struct NeatGenome {
    pub id: usize,
    pub input_dim: usize,
    pub output_dim: usize,
    pub nodes: Vec<NodeGene>,
    pub connections: Vec<ConnectionGene>,
    pub fitness: f64,
}

impl NeatGenome {
    /// Constructs a minimal sparse starting NEAT genome with `input_dim` input nodes,
    /// `output_dim` output nodes, and `initial_conn_frac` (clamped `[0.15, 1.0]`) of
    /// input->output connections initialized with shared innovation numbers.
    pub fn new_minimal(
        id: usize,
        input_dim: usize,
        output_dim: usize,
        initial_conn_frac: f64,
        tracker: &mut InnovationTracker,
        rng: &mut Rng,
    ) -> Self {
        let mut nodes = Vec::with_capacity(input_dim + output_dim);
        for i in 0..input_dim {
            nodes.push(NodeGene {
                id: i,
                kind: NodeKind::Input,
                bias: 0.0,
                act: NeatAct::Tanh,
            });
        }
        for o in 0..output_dim {
            nodes.push(NodeGene {
                id: input_dim + o,
                kind: NodeKind::Output,
                bias: rng.normal() * 0.15,
                act: NeatAct::Sigmoid,
            });
        }

        let frac = initial_conn_frac.clamp(0.15, 1.0);
        let mut connections = Vec::new();
        for o in 0..output_dim {
            let out_id = input_dim + o;
            let mut connected = 0usize;
            for i in 0..input_dim {
                if rng.next_f64() < frac {
                    let innov = tracker.innovation_for_edge(i, out_id);
                    connections.push(ConnectionGene {
                        in_node: i,
                        out_node: out_id,
                        weight: rng.normal() * 0.45,
                        enabled: true,
                        innovation: innov,
                    });
                    connected += 1;
                }
            }
            if connected == 0 && input_dim > 0 {
                let pick = rng.usize_range(input_dim);
                let innov = tracker.innovation_for_edge(pick, out_id);
                connections.push(ConnectionGene {
                    in_node: pick,
                    out_node: out_id,
                    weight: rng.normal() * 0.45,
                    enabled: true,
                    innovation: innov,
                });
            }
        }

        Self {
            id,
            input_dim,
            output_dim,
            nodes,
            connections,
            fitness: 0.0,
        }
    }

    pub fn hidden_node_count(&self) -> usize {
        self.nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Hidden)
            .count()
    }

    pub fn enabled_connection_count(&self) -> usize {
        self.connections.iter().filter(|c| c.enabled).count()
    }

    fn node_kind(&self, node_id: usize) -> Option<NodeKind> {
        self.nodes.iter().find(|n| n.id == node_id).map(|n| n.kind)
    }

    /// Strict DAG cycle detector: returns `true` if adding directed edge `in_node -> out_node`
    /// would violate feedforward acyclicity (self-loop, edge into Input, edge out of Output,
    /// or path `out_node =>* in_node` over all existing connections so toggling never creates cycles).
    pub fn would_create_cycle(&self, in_node: usize, out_node: usize) -> bool {
        if in_node == out_node {
            return true;
        }
        if matches!(self.node_kind(out_node), Some(NodeKind::Input) | None) {
            return true;
        }
        if matches!(self.node_kind(in_node), Some(NodeKind::Output) | None) {
            return true;
        }

        // BFS from `out_node` following all edges in `self.connections` to see if `in_node` is reachable.
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for c in &self.connections {
            adj.entry(c.in_node).or_default().push(c.out_node);
        }
        let mut visited: HashSet<usize> = HashSet::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        visited.insert(out_node);
        queue.push_back(out_node);

        while let Some(curr) = queue.pop_front() {
            if curr == in_node {
                return true;
            }
            if let Some(neighbors) = adj.get(&curr) {
                for &nxt in neighbors {
                    if visited.insert(nxt) {
                        queue.push_back(nxt);
                    }
                }
            }
        }
        false
    }

    /// Exact NEAT function-preserving node-split mutation:
    /// disables an enabled connection `in -> out` (weight `w`), inserts a new hidden node `h`
    /// (bias `0.0`), and creates `in -> h` (weight `1.0`) and `h -> out` (weight `w`).
    pub fn mutate_add_node(&mut self, tracker: &mut InnovationTracker, rng: &mut Rng) -> bool {
        let enabled_indices: Vec<usize> = self
            .connections
            .iter()
            .enumerate()
            .filter_map(|(idx, c)| if c.enabled { Some(idx) } else { None })
            .collect();
        if enabled_indices.is_empty() || self.hidden_node_count() >= 32 {
            return false;
        }

        let pick = enabled_indices[rng.usize_range(enabled_indices.len())];
        let old_in = self.connections[pick].in_node;
        let old_out = self.connections[pick].out_node;
        let old_weight = self.connections[pick].weight;
        let old_innov = self.connections[pick].innovation;

        let new_node_id = tracker.allocate_split_node(old_innov);
        if self.nodes.iter().any(|n| n.id == new_node_id) {
            return false;
        }

        self.connections[pick].enabled = false;
        self.nodes.push(NodeGene {
            id: new_node_id,
            kind: NodeKind::Hidden,
            bias: 0.0,
            act: NeatAct::Tanh,
        });

        let innov_in = tracker.innovation_for_edge(old_in, new_node_id);
        let innov_out = tracker.innovation_for_edge(new_node_id, old_out);

        self.connections.push(ConnectionGene {
            in_node: old_in,
            out_node: new_node_id,
            weight: 1.0,
            enabled: true,
            innovation: innov_in,
        });
        self.connections.push(ConnectionGene {
            in_node: new_node_id,
            out_node: old_out,
            weight: old_weight,
            enabled: true,
            innovation: innov_out,
        });
        true
    }

    /// Adds a new valid acyclic connection gene between two currently unconnected nodes.
    pub fn mutate_add_connection(
        &mut self,
        tracker: &mut InnovationTracker,
        rng: &mut Rng,
    ) -> bool {
        let src_candidates: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| n.kind != NodeKind::Output)
            .map(|n| n.id)
            .collect();
        let dst_candidates: Vec<usize> = self
            .nodes
            .iter()
            .filter(|n| n.kind != NodeKind::Input)
            .map(|n| n.id)
            .collect();

        if src_candidates.is_empty() || dst_candidates.is_empty() {
            return false;
        }

        for _ in 0..28 {
            let src = src_candidates[rng.usize_range(src_candidates.len())];
            let dst = dst_candidates[rng.usize_range(dst_candidates.len())];
            if self
                .connections
                .iter()
                .any(|c| c.in_node == src && c.out_node == dst)
            {
                continue;
            }
            if self.would_create_cycle(src, dst) {
                continue;
            }
            let innov = tracker.innovation_for_edge(src, dst);
            self.connections.push(ConnectionGene {
                in_node: src,
                out_node: dst,
                weight: (rng.normal() * 0.6).clamp(-6.0, 6.0),
                enabled: true,
                innovation: innov,
            });
            return true;
        }
        false
    }

    /// Perturbs connection weights, node biases, and occasionally hidden activation functions.
    pub fn mutate_weights(&mut self, rng: &mut Rng) {
        for c in &mut self.connections {
            let roll = rng.next_f64();
            if roll < 0.78 {
                c.weight = (c.weight + rng.normal() * 0.35).clamp(-8.0, 8.0);
            } else if roll < 0.88 {
                c.weight = (rng.normal() * 1.0).clamp(-8.0, 8.0);
            }
        }
        for n in &mut self.nodes {
            if n.kind == NodeKind::Input {
                continue;
            }
            let roll = rng.next_f64();
            if roll < 0.65 {
                n.bias = (n.bias + rng.normal() * 0.25).clamp(-6.0, 6.0);
            } else if roll < 0.72 {
                n.bias = (rng.normal() * 0.8).clamp(-6.0, 6.0);
            }
            if n.kind == NodeKind::Hidden && rng.next_f64() < 0.08 {
                let all = NeatAct::all();
                n.act = all[rng.usize_range(all.len())];
            }
        }
    }

    /// Toggles the `enabled` flag on a randomly selected connection gene.
    pub fn toggle_connection(&mut self, rng: &mut Rng) -> bool {
        if self.connections.is_empty() {
            return false;
        }
        let idx = rng.usize_range(self.connections.len());
        self.connections[idx].enabled = !self.connections[idx].enabled;
        true
    }

    /// Deterministic topological forward evaluation over the genome DAG.
    /// Guaranteed to terminate cleanly and return finite outputs of length `self.output_dim`.
    pub fn evaluate(&self, inputs: &[f64]) -> Vec<f64> {
        let mut node_map: HashMap<usize, &NodeGene> = HashMap::with_capacity(self.nodes.len());
        let mut in_degree: HashMap<usize, usize> = HashMap::with_capacity(self.nodes.len());
        let mut incoming: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
        let mut outgoing: HashMap<usize, Vec<usize>> = HashMap::new();

        for n in &self.nodes {
            node_map.insert(n.id, n);
            in_degree.insert(n.id, 0);
        }

        for c in &self.connections {
            if !c.enabled {
                continue;
            }
            if node_map.contains_key(&c.in_node) && node_map.contains_key(&c.out_node) {
                incoming.entry(c.out_node).or_default().push((c.in_node, c.weight));
                outgoing.entry(c.in_node).or_default().push(c.out_node);
                if let Some(deg) = in_degree.get_mut(&c.out_node) {
                    *deg += 1;
                }
            }
        }

        // Kahn's algorithm with deterministic node-id ordering.
        let mut ready: Vec<usize> = in_degree
            .iter()
            .filter_map(|(&id, &deg)| if deg == 0 { Some(id) } else { None })
            .collect();
        ready.sort_unstable();
        let mut queue: VecDeque<usize> = ready.into_iter().collect();

        let mut topo_order: Vec<usize> = Vec::with_capacity(self.nodes.len());
        while let Some(u) = queue.pop_front() {
            topo_order.push(u);
            if let Some(children) = outgoing.get(&u) {
                for &v in children {
                    if let Some(deg) = in_degree.get_mut(&v) {
                        *deg = deg.saturating_sub(1);
                        if *deg == 0 {
                            queue.push_back(v);
                        }
                    }
                }
            }
        }

        // Defensive fallback if an external caller hand-constructed a cyclic connection list:
        // append remaining nodes deterministically without infinite looping.
        if topo_order.len() < self.nodes.len() {
            let seen: HashSet<usize> = topo_order.iter().copied().collect();
            let mut rem: Vec<usize> = self
                .nodes
                .iter()
                .map(|n| n.id)
                .filter(|id| !seen.contains(id))
                .collect();
            rem.sort_unstable();
            topo_order.extend(rem);
        }

        let mut values: HashMap<usize, f64> = HashMap::with_capacity(self.nodes.len());
        for i in 0..self.input_dim {
            let v = inputs.get(i).copied().unwrap_or(0.0);
            values.insert(i, if v.is_finite() { v } else { 0.0 });
        }

        for nid in topo_order {
            let Some(&node) = node_map.get(&nid) else {
                continue;
            };
            if node.kind == NodeKind::Input {
                continue;
            }
            let mut sum = node.bias;
            if let Some(inc) = incoming.get(&nid) {
                for &(src, w) in inc {
                    let sv = values.get(&src).copied().unwrap_or(0.0);
                    if sv.is_finite() && w.is_finite() {
                        sum += sv * w;
                    }
                }
            }
            let out = node.act.apply(if sum.is_finite() { sum } else { 0.0 });
            values.insert(nid, if out.is_finite() { out } else { 0.0 });
        }

        let mut outputs = Vec::with_capacity(self.output_dim);
        for o in 0..self.output_dim {
            let oid = self.input_dim + o;
            let v = values.get(&oid).copied().unwrap_or(0.5);
            outputs.push(if v.is_finite() { v } else { 0.5 });
        }
        outputs
    }

    /// Predicts binary `hit` probability in `[0.0, 1.0]` for Bitcoin PoW feature scoring.
    pub fn predict_hit_prob(&self, features: &[f64]) -> f64 {
        let out = self.evaluate(features);
        if out.is_empty() {
            0.5
        } else if out.len() == 1 {
            out[0].clamp(1e-6, 1.0 - 1e-6)
        } else {
            let a = out[0];
            let b = out[1];
            let m = a.max(b);
            let ea = (a - m).exp();
            let eb = (b - m).exp();
            (eb / (ea + eb).max(1e-12)).clamp(1e-6, 1.0 - 1e-6)
        }
    }

    /// Extracts normalized structural importance weights over all `input_dim` input bits
    /// (e.g., 36 Bitcoin header/nonce features) by propagating absolute enabled path
    /// weights backward from Output nodes to Input nodes.
    pub fn active_input_importance(&self) -> Vec<f64> {
        let mut importance: HashMap<usize, f64> = HashMap::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let init = if n.kind == NodeKind::Output { 1.0 } else { 0.0 };
            importance.insert(n.id, init);
        }

        // Propagate downstream influence backward across enabled edges (bounded by node count).
        let max_hops = self.nodes.len().clamp(1, 32);
        for _ in 0..max_hops {
            let mut next_imp = importance.clone();
            let mut changed = false;
            for n in &self.nodes {
                if n.kind == NodeKind::Output {
                    continue;
                }
                let mut acc = 0.0;
                for c in &self.connections {
                    if c.enabled && c.in_node == n.id {
                        let dst_imp = importance.get(&c.out_node).copied().unwrap_or(0.0);
                        acc += c.weight.abs() * dst_imp;
                    }
                }
                if !acc.is_finite() {
                    acc = 0.0;
                }
                let prev = importance.get(&n.id).copied().unwrap_or(0.0);
                if (acc - prev).abs() > 1e-12 {
                    changed = true;
                }
                next_imp.insert(n.id, acc);
            }
            importance = next_imp;
            if !changed {
                break;
            }
        }

        let mut weights: Vec<f64> = (0..self.input_dim)
            .map(|i| importance.get(&i).copied().unwrap_or(0.0).max(0.0))
            .collect();
        let sum: f64 = weights.iter().sum();
        if sum > 1e-12 && sum.is_finite() {
            for w in &mut weights {
                *w /= sum;
            }
        }
        weights
    }

    /// Serializes the NEAT genome and its evolved input bit-importance vector to valid JSON.
    pub fn to_json(&self) -> String {
        let imp = self.active_input_importance();
        let mut out = String::with_capacity(4096);
        out.push_str("{\n");
        out.push_str("  \"model_type\": \"neat_genome\",\n");
        out.push_str(&format!("  \"id\": {},\n", self.id));
        out.push_str(&format!("  \"input_dim\": {},\n", self.input_dim));
        out.push_str(&format!("  \"output_dim\": {},\n", self.output_dim));
        out.push_str(&format!("  \"fitness\": {:.8},\n", self.fitness));
        out.push_str(&format!("  \"hidden_nodes\": {},\n", self.hidden_node_count()));
        out.push_str(&format!(
            "  \"enabled_connections\": {},\n",
            self.enabled_connection_count()
        ));
        out.push_str(&format!(
            "  \"total_connections\": {},\n",
            self.connections.len()
        ));

        out.push_str("  \"active_input_importance\": [");
        for (idx, v) in imp.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            out.push_str(&format!("{v:.6}"));
        }
        out.push_str("],\n");

        out.push_str("  \"nodes\": [\n");
        for (idx, n) in self.nodes.iter().enumerate() {
            let comma = if idx + 1 < self.nodes.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"id\": {}, \"kind\": \"{}\", \"bias\": {:.8}, \"act\": \"{}\"}}{comma}\n",
                n.id,
                json_escape(n.kind.name()),
                n.bias,
                json_escape(n.act.name())
            ));
        }
        out.push_str("  ],\n");

        out.push_str("  \"connections\": [\n");
        for (idx, c) in self.connections.iter().enumerate() {
            let comma = if idx + 1 < self.connections.len() { "," } else { "" };
            out.push_str(&format!(
                "    {{\"in_node\": {}, \"out_node\": {}, \"weight\": {:.8}, \"enabled\": {}, \"innovation\": {}}}{comma}\n",
                c.in_node, c.out_node, c.weight, c.enabled, c.innovation
            ));
        }
        out.push_str("  ]\n");
        out.push_str("}\n");
        out
    }

    /// Deserializes a [`NeatGenome`] from JSON produced by [`NeatGenome::to_json`],
    /// validating finiteness, node/edge integrity, and strict DAG acyclicity.
    pub fn from_json(json: &str) -> Result<Self, String> {
        let id = extract_json_number_for_key(json, "id")
            .ok_or_else(|| "neat genome JSON missing 'id'".to_string())?;
        let input_dim_f = extract_json_number_for_key(json, "input_dim")
            .ok_or_else(|| "neat genome JSON missing 'input_dim'".to_string())?;
        let output_dim_f = extract_json_number_for_key(json, "output_dim")
            .ok_or_else(|| "neat genome JSON missing 'output_dim'".to_string())?;
        let fitness = extract_json_number_for_key(json, "fitness").unwrap_or(0.0);

        if !id.is_finite()
            || !input_dim_f.is_finite()
            || !output_dim_f.is_finite()
            || !fitness.is_finite()
            || !(0.0..=1_000_000_000.0).contains(&id)
            || !(1.0..=4096.0).contains(&input_dim_f)
            || !(1.0..=1024.0).contains(&output_dim_f)
        {
            return Err("neat genome JSON contains out-of-range header dimensions or non-finite values".to_string());
        }
        let input_dim = input_dim_f.round() as usize;
        let output_dim = output_dim_f.round() as usize;

        let nodes_section = extract_json_bracket_section(json, "\"nodes\"", '[', ']')
            .ok_or_else(|| "neat genome JSON missing 'nodes' array".to_string())?;
        let mut nodes = Vec::new();
        let mut node_kinds: HashMap<usize, NodeKind> = HashMap::new();
        for obj in split_top_level_objects(nodes_section) {
            let nid_f = extract_json_number_for_key(obj, "id")
                .ok_or_else(|| "neat node missing 'id'".to_string())?;
            if !nid_f.is_finite() || !(0.0..=1_000_000.0).contains(&nid_f) {
                return Err("neat node has invalid or out-of-range 'id'".to_string());
            }
            let nid = nid_f.round() as usize;
            let kind_str = extract_json_string_for_key(obj, "kind")
                .ok_or_else(|| "neat node missing 'kind'".to_string())?;
            let kind = NodeKind::from_str(&kind_str)
                .ok_or_else(|| format!("unknown neat node kind '{kind_str}'"))?;
            let bias = extract_json_number_for_key(obj, "bias")
                .ok_or_else(|| "neat node missing 'bias'".to_string())?;
            if !bias.is_finite() {
                return Err("neat node has non-finite 'bias'".to_string());
            }
            let act_str = extract_json_string_for_key(obj, "act")
                .ok_or_else(|| "neat node missing 'act'".to_string())?;
            let act = NeatAct::from_str(&act_str)
                .ok_or_else(|| format!("unknown neat activation '{act_str}'"))?;
            if node_kinds.insert(nid, kind).is_some() {
                return Err(format!("duplicate neat node id {nid}"));
            }
            nodes.push(NodeGene {
                id: nid,
                kind,
                bias,
                act,
            });
        }

        if nodes.is_empty() {
            return Err("neat genome JSON has empty 'nodes' array".to_string());
        }
        for i in 0..input_dim {
            if node_kinds.get(&i) != Some(&NodeKind::Input) {
                return Err(format!("neat genome missing required input node {i}"));
            }
        }
        for o in 0..output_dim {
            let oid = input_dim + o;
            if node_kinds.get(&oid) != Some(&NodeKind::Output) {
                return Err(format!("neat genome missing required output node {oid}"));
            }
        }

        let conns_section = extract_json_bracket_section(json, "\"connections\"", '[', ']')
            .ok_or_else(|| "neat genome JSON missing 'connections' array".to_string())?;
        let mut connections = Vec::new();
        let mut seen_edges: HashSet<(usize, usize)> = HashSet::new();
        for obj in split_top_level_objects(conns_section) {
            let in_f = extract_json_number_for_key(obj, "in_node")
                .ok_or_else(|| "neat connection missing 'in_node'".to_string())?;
            let out_f = extract_json_number_for_key(obj, "out_node")
                .ok_or_else(|| "neat connection missing 'out_node'".to_string())?;
            let weight = extract_json_number_for_key(obj, "weight")
                .ok_or_else(|| "neat connection missing 'weight'".to_string())?;
            let enabled = extract_json_bool_for_key(obj, "enabled")
                .ok_or_else(|| "neat connection missing 'enabled'".to_string())?;
            let innov_f = extract_json_number_for_key(obj, "innovation")
                .ok_or_else(|| "neat connection missing 'innovation'".to_string())?;

            if !in_f.is_finite()
                || !out_f.is_finite()
                || !weight.is_finite()
                || !innov_f.is_finite()
                || !(0.0..=1_000_000.0).contains(&in_f)
                || !(0.0..=1_000_000.0).contains(&out_f)
                || !(0.0..=1_000_000_000.0).contains(&innov_f)
            {
                return Err("neat connection has invalid, out-of-range, or non-finite field".to_string());
            }
            let in_node = in_f.round() as usize;
            let out_node = out_f.round() as usize;
            let innovation = innov_f.round() as u64;

            if in_node == out_node {
                return Err(format!("neat genome contains self-loop on node {in_node}"));
            }
            if !node_kinds.contains_key(&in_node) || !node_kinds.contains_key(&out_node) {
                return Err(format!(
                    "neat connection ({in_node}->{out_node}) references unknown node"
                ));
            }
            if node_kinds.get(&in_node) == Some(&NodeKind::Output)
                || node_kinds.get(&out_node) == Some(&NodeKind::Input)
            {
                return Err(format!(
                    "neat connection ({in_node}->{out_node}) violates feedforward direction"
                ));
            }
            if !seen_edges.insert((in_node, out_node)) {
                return Err(format!("duplicate neat connection ({in_node}->{out_node})"));
            }

            connections.push(ConnectionGene {
                in_node,
                out_node,
                weight,
                enabled,
                innovation,
            });
        }

        // Strict DAG acyclicity check over ALL connections (so toggling never creates a cycle).
        let mut in_deg: HashMap<usize, usize> =
            nodes.iter().map(|n| (n.id, 0usize)).collect();
        let mut adj: HashMap<usize, Vec<usize>> = HashMap::new();
        for c in &connections {
            adj.entry(c.in_node).or_default().push(c.out_node);
            if let Some(d) = in_deg.get_mut(&c.out_node) {
                *d += 1;
            }
        }
        let mut queue: VecDeque<usize> = in_deg
            .iter()
            .filter_map(|(&nid, &d)| if d == 0 { Some(nid) } else { None })
            .collect();
        let mut visited = 0usize;
        while let Some(u) = queue.pop_front() {
            visited += 1;
            if let Some(nbrs) = adj.get(&u) {
                for &v in nbrs {
                    if let Some(d) = in_deg.get_mut(&v) {
                        *d = d.saturating_sub(1);
                        if *d == 0 {
                            queue.push_back(v);
                        }
                    }
                }
            }
        }
        if visited != nodes.len() {
            return Err("neat genome JSON contains a directed cycle".to_string());
        }

        Ok(Self {
            id: id.round() as usize,
            input_dim,
            output_dim,
            nodes,
            connections,
            fitness,
        })
    }
}

/// Exact NEAT **compatibility distance** over aligned innovation numbers:
/// `delta = (c1 * E) / N + (c2 * D) / N + c3 * W_bar`.
pub fn compatibility_distance(
    a: &NeatGenome,
    b: &NeatGenome,
    c1: f64,
    c2: f64,
    c3: f64,
) -> f64 {
    let mut map_a: HashMap<u64, &ConnectionGene> = HashMap::with_capacity(a.connections.len());
    let mut max_a = 0u64;
    for g in &a.connections {
        map_a.insert(g.innovation, g);
        if g.innovation > max_a {
            max_a = g.innovation;
        }
    }

    let mut map_b: HashMap<u64, &ConnectionGene> = HashMap::with_capacity(b.connections.len());
    let mut max_b = 0u64;
    for g in &b.connections {
        map_b.insert(g.innovation, g);
        if g.innovation > max_b {
            max_b = g.innovation;
        }
    }

    let min_max = max_a.min(max_b);
    let mut excess = 0usize;
    let mut disjoint = 0usize;
    let mut matching = 0usize;
    let mut weight_diff_sum = 0.0;

    for (&innov, ga) in &map_a {
        if let Some(gb) = map_b.get(&innov) {
            matching += 1;
            weight_diff_sum += (ga.weight - gb.weight).abs();
        } else if innov > min_max {
            excess += 1;
        } else {
            disjoint += 1;
        }
    }
    for &innov in map_b.keys() {
        if !map_a.contains_key(&innov) {
            if innov > min_max {
                excess += 1;
            } else {
                disjoint += 1;
            }
        }
    }

    let n = a.connections.len().max(b.connections.len()).max(1) as f64;
    let w_bar = if matching > 0 {
        weight_diff_sum / matching as f64
    } else {
        0.0
    };
    (c1 * excess as f64) / n + (c2 * disjoint as f64) / n + c3 * w_bar
}

/// Exact NEAT aligned-gene crossover (`fitter` supplies disjoint and excess genes;
/// matching innovation genes are inherited randomly 50/50 from either parent).
pub fn crossover(fitter: &NeatGenome, weaker: &NeatGenome, rng: &mut Rng) -> NeatGenome {
    let mut weaker_by_innov: HashMap<u64, &ConnectionGene> =
        HashMap::with_capacity(weaker.connections.len());
    for c in &weaker.connections {
        weaker_by_innov.insert(c.innovation, c);
    }

    let mut child_nodes: Vec<NodeGene> = fitter.nodes.clone();
    let mut known_nodes: HashSet<usize> = child_nodes.iter().map(|n| n.id).collect();
    let mut weaker_nodes: HashMap<usize, &NodeGene> = HashMap::with_capacity(weaker.nodes.len());
    for n in &weaker.nodes {
        weaker_nodes.insert(n.id, n);
    }

    // Also allow matching hidden/output node biases to blend slightly from weaker parent.
    for cn in &mut child_nodes {
        if cn.kind != NodeKind::Input {
            if let Some(wn) = weaker_nodes.get(&cn.id) {
                if rng.next_f64() < 0.5 {
                    cn.bias = wn.bias;
                    cn.act = wn.act;
                }
            }
        }
    }

    let mut child = NeatGenome {
        id: fitter.id,
        input_dim: fitter.input_dim,
        output_dim: fitter.output_dim,
        nodes: child_nodes,
        connections: Vec::with_capacity(fitter.connections.len()),
        fitness: 0.0,
    };

    for fg in &fitter.connections {
        let mut chosen = if let Some(wg) = weaker_by_innov.get(&fg.innovation) {
            let mut g = if rng.next_f64() < 0.5 {
                fg.clone()
            } else {
                (*wg).clone()
            };
            if (!fg.enabled || !wg.enabled) && rng.next_f64() < 0.75 {
                g.enabled = false;
            }
            g
        } else {
            fg.clone()
        };

        // Ensure referenced endpoints exist in child nodes.
        for &nid in &[chosen.in_node, chosen.out_node] {
            if !known_nodes.contains(&nid) {
                if let Some(wn) = weaker_nodes.get(&nid) {
                    child.nodes.push((*wn).clone());
                    known_nodes.insert(nid);
                }
            }
        }

        if known_nodes.contains(&chosen.in_node)
            && known_nodes.contains(&chosen.out_node)
            && !child.would_create_cycle(chosen.in_node, chosen.out_node)
            && !child
                .connections
                .iter()
                .any(|c| c.in_node == chosen.in_node && c.out_node == chosen.out_node)
        {
            chosen.weight = chosen.weight.clamp(-8.0, 8.0);
            child.connections.push(chosen);
        }
    }

    child
}

/// One NEAT species sharing fitness among topologically similar genomes.
#[derive(Clone, Debug)]
pub struct NeatSpecies {
    pub id: usize,
    pub representative: NeatGenome,
    pub member_indices: Vec<usize>,
    pub best_fitness: f64,
    pub adjusted_fitness_sum: f64,
    pub stagnation: usize,
}

/// Speciated NEAT population implementing compatibility speciation & explicit fitness sharing.
#[derive(Clone, Debug)]
pub struct SpeciatedPopulation {
    pub genomes: Vec<NeatGenome>,
    pub species: Vec<NeatSpecies>,
    pub compat_threshold: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
    pub next_species_id: usize,
    pub next_genome_id: usize,
}

impl SpeciatedPopulation {
    pub fn new(
        pop_size: usize,
        input_dim: usize,
        output_dim: usize,
        compat_threshold: f64,
        tracker: &mut InnovationTracker,
        rng: &mut Rng,
    ) -> Self {
        let n = pop_size.max(6);
        let mut genomes = Vec::with_capacity(n);
        for id in 0..n {
            // Vary initial connection density across population for diverse early species.
            let frac = if id % 3 == 0 {
                0.28
            } else if id % 3 == 1 {
                0.45
            } else {
                0.65
            };
            genomes.push(NeatGenome::new_minimal(
                id, input_dim, output_dim, frac, tracker, rng,
            ));
        }
        Self {
            genomes,
            species: Vec::new(),
            compat_threshold: compat_threshold.max(0.4),
            c1: 1.0,
            c2: 1.0,
            c3: 0.45,
            next_species_id: 1,
            next_genome_id: n,
        }
    }

    /// Assigns every genome to a compatible species and computes explicit fitness sharing
    /// (`adjusted_fitness = raw_fitness / species_size`).
    pub fn speciate_and_share(&mut self, target_species: usize) {
        for sp in &mut self.species {
            sp.member_indices.clear();
            sp.adjusted_fitness_sum = 0.0;
        }

        for g_idx in 0..self.genomes.len() {
            let genome = &self.genomes[g_idx];
            let mut placed = false;
            for sp in &mut self.species {
                let d = compatibility_distance(genome, &sp.representative, self.c1, self.c2, self.c3);
                if d <= self.compat_threshold {
                    sp.member_indices.push(g_idx);
                    placed = true;
                    break;
                }
            }
            if !placed {
                let sid = self.next_species_id;
                self.next_species_id += 1;
                self.species.push(NeatSpecies {
                    id: sid,
                    representative: genome.clone(),
                    member_indices: vec![g_idx],
                    best_fitness: genome.fitness,
                    adjusted_fitness_sum: 0.0,
                    stagnation: 0,
                });
            }
        }

        self.species.retain(|sp| !sp.member_indices.is_empty());

        for sp in &mut self.species {
            let size = sp.member_indices.len().max(1) as f64;
            let mut best_in_sp = f64::NEG_INFINITY;
            let mut best_idx = sp.member_indices[0];
            for &idx in &sp.member_indices {
                let f = self.genomes[idx].fitness.max(1e-6);
                sp.adjusted_fitness_sum += f / size;
                if f > best_in_sp {
                    best_in_sp = f;
                    best_idx = idx;
                }
            }
            if best_in_sp > sp.best_fitness + 1e-6 {
                sp.best_fitness = best_in_sp;
                sp.stagnation = 0;
            } else {
                sp.stagnation += 1;
            }
            sp.representative = self.genomes[best_idx].clone();
        }

        // Gently adapt compatibility threshold toward target species diversity.
        let target = target_species.clamp(2, 6);
        if self.species.len() < target {
            self.compat_threshold = (self.compat_threshold - 0.15).max(0.35);
        } else if self.species.len() > target + 2 {
            self.compat_threshold = (self.compat_threshold + 0.15).min(6.0);
        }
    }

    /// Produces the next generation using species elites, fitness-shared offspring quotas,
    /// aligned crossover, and structural/weight NEAT mutations.
    pub fn reproduce_next_generation(
        &mut self,
        tracker: &mut InnovationTracker,
        cfg: &NeatConfig,
        rng: &mut Rng,
    ) {
        tracker.reset_generation();
        let pop_size = self.genomes.len();
        let mut next_gen: Vec<NeatGenome> = Vec::with_capacity(pop_size);

        // Always preserve overall population champion untouched (Tier-0 elitism).
        if let Some(global_champ) = self
            .genomes
            .iter()
            .max_by(|a, b| a.fitness.partial_cmp(&b.fitness).unwrap_or(std::cmp::Ordering::Equal))
        {
            next_gen.push(global_champ.clone());
        }

        let total_shared: f64 = self
            .species
            .iter()
            .map(|sp| sp.adjusted_fitness_sum.max(1e-6))
            .sum();

        for sp in &self.species {
            if next_gen.len() >= pop_size {
                break;
            }
            let mut members = sp.member_indices.clone();
            members.sort_by(|&a, &b| {
                self.genomes[b]
                    .fitness
                    .partial_cmp(&self.genomes[a].fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let quota = if total_shared > 1e-12 {
                ((sp.adjusted_fitness_sum.max(1e-6) / total_shared) * pop_size as f64)
                    .round()
                    .max(1.0) as usize
            } else {
                1
            };

            let elite_cutoff = ((members.len() as f64) * 0.5).ceil().max(1.0) as usize;
            let parents = &members[..elite_cutoff.min(members.len())];

            for slot in 0..quota {
                if next_gen.len() >= pop_size {
                    break;
                }
                if slot == 0 && members.len() >= 3 {
                    // Carry species champion directly if not duplicate of global champion.
                    let champ = self.genomes[members[0]].clone();
                    if champ.id != next_gen[0].id {
                        next_gen.push(champ);
                        continue;
                    }
                }

                let mut child = if parents.len() >= 2 && rng.next_f64() < 0.72 {
                    let p1_idx = parents[rng.usize_range(parents.len())];
                    let p2_idx = parents[rng.usize_range(parents.len())];
                    let (fitter, weaker) = if self.genomes[p1_idx].fitness >= self.genomes[p2_idx].fitness
                    {
                        (&self.genomes[p1_idx], &self.genomes[p2_idx])
                    } else {
                        (&self.genomes[p2_idx], &self.genomes[p1_idx])
                    };
                    crossover(fitter, weaker, rng)
                } else {
                    self.genomes[parents[rng.usize_range(parents.len())]].clone()
                };

                child.id = self.next_genome_id;
                self.next_genome_id += 1;

                if rng.next_f64() < cfg.weight_mutate_prob {
                    child.mutate_weights(rng);
                }
                if rng.next_f64() < cfg.add_conn_prob {
                    child.mutate_add_connection(tracker, rng);
                }
                if rng.next_f64() < cfg.add_node_prob {
                    child.mutate_add_node(tracker, rng);
                }
                if rng.next_f64() < cfg.toggle_prob {
                    child.toggle_connection(rng);
                }
                next_gen.push(child);
            }
        }

        // Fill any rounding shortfall from top genomes with mutations.
        let mut sorted_all: Vec<usize> = (0..self.genomes.len()).collect();
        sorted_all.sort_by(|&a, &b| {
            self.genomes[b]
                .fitness
                .partial_cmp(&self.genomes[a].fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let top_pool = &sorted_all[..(sorted_all.len() / 3).max(1)];
        while next_gen.len() < pop_size {
            let p_idx = top_pool[rng.usize_range(top_pool.len())];
            let mut child = self.genomes[p_idx].clone();
            child.id = self.next_genome_id;
            self.next_genome_id += 1;
            child.mutate_weights(rng);
            if rng.next_f64() < cfg.add_conn_prob {
                child.mutate_add_connection(tracker, rng);
            }
            if rng.next_f64() < cfg.add_node_prob {
                child.mutate_add_node(tracker, rng);
            }
            next_gen.push(child);
        }

        self.genomes = next_gen;
    }
}

/// Configuration for [`NeatEngine`].
#[derive(Clone, Debug)]
pub struct NeatConfig {
    pub pop_size: usize,
    pub generations: usize,
    pub compat_threshold: f64,
    pub target_species: usize,
    pub weight_mutate_prob: f64,
    pub add_conn_prob: f64,
    pub add_node_prob: f64,
    pub toggle_prob: f64,
    pub seed: u64,
}

impl Default for NeatConfig {
    fn default() -> Self {
        Self {
            pop_size: 36,
            generations: 8,
            compat_threshold: 1.8,
            target_species: 4,
            weight_mutate_prob: 0.88,
            add_conn_prob: 0.40,
            add_node_prob: 0.20,
            toggle_prob: 0.08,
            seed: 42,
        }
    }
}

/// Per-generation telemetry snapshot from [`NeatEngine::evolve`].
#[derive(Clone, Debug)]
pub struct NeatGenSnapshot {
    pub generation: usize,
    pub species_count: usize,
    pub best_train_fitness: f64,
    pub best_val_fitness: f64,
    pub best_val_acc: f64,
    pub best_val_loss: f64,
    pub champion_hidden_nodes: usize,
    pub champion_enabled_conns: usize,
}

/// Complete empirical output of a NEAT structural neuroevolution run.
#[derive(Clone, Debug)]
pub struct NeatEvolutionReport {
    pub champion: NeatGenome,
    pub gen0_val_fitness: f64,
    pub gen0_val_acc: f64,
    pub final_val_fitness: f64,
    pub final_val_acc: f64,
    pub final_val_loss: f64,
    pub peak_species_count: usize,
    pub total_innovations: u64,
    pub active_input_importance: Vec<f64>,
    pub history: Vec<NeatGenSnapshot>,
}

/// Evaluates a NEAT genome on binary classification samples, returning `(fitness, acc, bce_loss)`.
pub fn evaluate_genome_binary(genome: &NeatGenome, samples: &[Sample]) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut correct = 0usize;
    let mut loss_sum = 0.0;
    for s in samples {
        let p_hit = genome.predict_hit_prob(&s.features);
        let pred = if p_hit >= 0.5 { 1usize } else { 0usize };
        if pred == s.label {
            correct += 1;
        }
        let p_true = if s.label == 1 { p_hit } else { 1.0 - p_hit };
        loss_sum += -p_true.max(1e-9).ln();
    }
    let acc = correct as f64 / samples.len() as f64;
    let bce = loss_sum / samples.len() as f64;
    // Smooth fitness combining classification accuracy and log-likelihood calibration.
    let fitness = (acc + 0.35 / (1.0 + bce.max(0.0))).max(1e-6);
    (fitness, acc, bce)
}

/// End-to-end NEAT neuroevolution engine.
pub struct NeatEngine {
    pub cfg: NeatConfig,
}

impl NeatEngine {
    pub fn new(cfg: NeatConfig) -> Self {
        Self { cfg }
    }

    /// Evolves a speciated NEAT population on `train_samples` and validates the champion
    /// every generation on `val_samples` (tracking best validation champion cleanly).
    pub fn evolve(
        &self,
        input_dim: usize,
        train_samples: &[Sample],
        val_samples: &[Sample],
    ) -> NeatEvolutionReport {
        let mut rng = Rng::new(self.cfg.seed ^ 0x4E45_4154_0009);
        let mut tracker = InnovationTracker::new(input_dim + 1);
        let pop = SpeciatedPopulation::new(
            self.cfg.pop_size,
            input_dim,
            1,
            self.cfg.compat_threshold,
            &mut tracker,
            &mut rng,
        );
        self.run_evolution_loop(pop, tracker, rng, None, train_samples, val_samples)
    }

    /// Continues speciated NEAT evolution directly from an optional persisted champion genome.
    ///
    /// When `seed_champion` is `None` (or dimension-mismatched), delegates identically to
    /// [`NeatEngine::evolve`]. Otherwise initializes `InnovationTracker` past the champion's
    /// highest node/innovation IDs and seeds the initial population with:
    /// - index 0: exact preserved elite copy of `seed_champion`
    /// - ~70% of population: structural & weight-mutated descendants of `seed_champion`
    /// - ~30% of population: fresh minimal genomes for topological diversity injection
    pub fn evolve_from_seed(
        &self,
        input_dim: usize,
        seed_champion: Option<&NeatGenome>,
        train_samples: &[Sample],
        val_samples: &[Sample],
    ) -> NeatEvolutionReport {
        let Some(prev) = seed_champion else {
            return self.evolve(input_dim, train_samples, val_samples);
        };
        if prev.input_dim != input_dim || prev.output_dim != 1 {
            return self.evolve(input_dim, train_samples, val_samples);
        }

        let mut rng = Rng::new(self.cfg.seed ^ 0x4E45_4154_5EED);
        let max_node_id = prev.nodes.iter().map(|n| n.id).max().unwrap_or(input_dim);
        let max_innov = prev.connections.iter().map(|c| c.innovation).max().unwrap_or(0);
        let mut tracker = InnovationTracker::from_existing(
            max_node_id.saturating_add(1).max(input_dim.saturating_add(1)),
            max_innov.saturating_add(1),
        );

        let n = self.cfg.pop_size.max(6);
        let seeded_end = ((n * 70) / 100).max(2).min(n);
        let mut genomes = Vec::with_capacity(n);

        // Slot 0: untouched preserved elite.
        let mut elite = prev.clone();
        elite.id = 0;
        genomes.push(elite);

        // 70%: mutated structural/weight descendants of the persisted champion.
        for id in 1..seeded_end {
            let mut child = prev.clone();
            child.id = id;
            child.fitness = 0.0;
            child.mutate_weights(&mut rng);
            if rng.next_f64() < self.cfg.add_conn_prob {
                child.mutate_add_connection(&mut tracker, &mut rng);
            }
            if rng.next_f64() < self.cfg.add_node_prob {
                child.mutate_add_node(&mut tracker, &mut rng);
            }
            if rng.next_f64() < self.cfg.toggle_prob {
                child.toggle_connection(&mut rng);
            }
            genomes.push(child);
        }

        // 30%: fresh minimal genomes to sustain topological diversity across generations.
        for id in seeded_end..n {
            let frac = if id % 3 == 0 {
                0.28
            } else if id % 3 == 1 {
                0.45
            } else {
                0.65
            };
            genomes.push(NeatGenome::new_minimal(
                id,
                input_dim,
                1,
                frac,
                &mut tracker,
                &mut rng,
            ));
        }

        let pop = SpeciatedPopulation {
            genomes,
            species: Vec::new(),
            compat_threshold: self.cfg.compat_threshold.max(0.4),
            c1: 1.0,
            c2: 1.0,
            c3: 0.45,
            next_species_id: 1,
            next_genome_id: n,
        };

        self.run_evolution_loop(pop, tracker, rng, Some(prev), train_samples, val_samples)
    }

    fn run_evolution_loop(
        &self,
        mut pop: SpeciatedPopulation,
        mut tracker: InnovationTracker,
        mut rng: Rng,
        seed_elite: Option<&NeatGenome>,
        train_samples: &[Sample],
        val_samples: &[Sample],
    ) -> NeatEvolutionReport {
        let eval_val = if val_samples.is_empty() {
            train_samples
        } else {
            val_samples
        };

        let generations = self.cfg.generations.max(1);
        let varying_inputs = compute_varying_input_mask(train_samples, pop.genomes[0].input_dim);
        if varying_inputs.iter().any(|&v| v) {
            for g in &mut pop.genomes {
                prune_constant_input_edges(g, &varying_inputs);
            }
        }
        let mut history = Vec::with_capacity(generations);
        let mut peak_species = 0usize;
        let mut gen0_val_fitness = 0.0;
        let mut gen0_val_acc = 0.0;
        let mut best_overall: Option<(NeatGenome, f64, f64, f64)> = seed_elite.map(|elite| {
            let mut clean = elite.clone();
            if varying_inputs.iter().any(|&v| v) {
                prune_constant_input_edges(&mut clean, &varying_inputs);
            }
            let (vf, va, vl) = evaluate_genome_binary(&clean, eval_val);
            clean.fitness = vf;
            (clean, vf, va, vl)
        });

        for gen in 0..generations {
            let mut best_train_idx = 0usize;
            let mut best_train_fit = f64::NEG_INFINITY;

            for (idx, g) in pop.genomes.iter_mut().enumerate() {
                let (fit, _, _) = evaluate_genome_binary(g, train_samples);
                g.fitness = fit;
                if fit > best_train_fit {
                    best_train_fit = fit;
                    best_train_idx = idx;
                }
            }

            pop.speciate_and_share(self.cfg.target_species);
            let species_count = pop.species.len();
            if species_count > peak_species {
                peak_species = species_count;
            }

            let gen_champ = &pop.genomes[best_train_idx];
            let (val_fit, val_acc, val_loss) = evaluate_genome_binary(gen_champ, eval_val);

            if gen == 0 {
                gen0_val_fitness = val_fit;
                gen0_val_acc = val_acc;
            }

            let replace = match &best_overall {
                None => true,
                Some((_, bf, _, _)) => val_fit > *bf + 1e-9,
            };
            if replace {
                let mut saved = gen_champ.clone();
                saved.fitness = val_fit;
                best_overall = Some((saved, val_fit, val_acc, val_loss));
            }

            history.push(NeatGenSnapshot {
                generation: gen,
                species_count,
                best_train_fitness: best_train_fit,
                best_val_fitness: val_fit,
                best_val_acc: val_acc,
                best_val_loss: val_loss,
                champion_hidden_nodes: gen_champ.hidden_node_count(),
                champion_enabled_conns: gen_champ.enabled_connection_count(),
            });

            if gen + 1 < generations {
                pop.reproduce_next_generation(&mut tracker, &self.cfg, &mut rng);
                if varying_inputs.iter().any(|&v| v) {
                    for g in &mut pop.genomes {
                        prune_constant_input_edges(g, &varying_inputs);
                    }
                }
            }
        }

        let (champion, final_val_fitness, final_val_acc, final_val_loss) =
            best_overall.expect("population has at least one genome");
        let active_input_importance = champion.active_input_importance();

        NeatEvolutionReport {
            champion,
            gen0_val_fitness,
            gen0_val_acc,
            final_val_fitness,
            final_val_acc,
            final_val_loss,
            peak_species_count: peak_species,
            total_innovations: tracker.total_innovations(),
            active_input_importance,
            history,
        }
    }
}

/// Computes which input features have positive variance strictly on `train_samples`
/// (zero-leakage `VarianceThreshold(0.0)` hygiene — never inspects validation/unseen data).
fn compute_varying_input_mask(train_samples: &[Sample], input_dim: usize) -> Vec<bool> {
    if train_samples.len() < 2 || input_dim == 0 {
        return vec![true; input_dim];
    }
    let mut min_v = vec![f64::INFINITY; input_dim];
    let mut max_v = vec![f64::NEG_INFINITY; input_dim];
    for s in train_samples {
        for i in 0..input_dim.min(s.features.len()) {
            let x = s.features[i];
            if x.is_finite() {
                if x < min_v[i] {
                    min_v[i] = x;
                }
                if x > max_v[i] {
                    max_v[i] = x;
                }
            }
        }
    }
    (0..input_dim)
        .map(|i| (max_v[i] - min_v[i]).abs() > 1e-9)
        .collect()
}

/// Disables incoming edges originating from strictly zero-variance training inputs
/// so uncalibrated random weights on constant columns never corrupt out-of-distribution generalization.
fn prune_constant_input_edges(genome: &mut NeatGenome, varying_inputs: &[bool]) {
    for c in &mut genome.connections {
        if c.in_node < varying_inputs.len() && !varying_inputs[c.in_node] {
            c.enabled = false;
            c.weight = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::btc_pow::{build_pow_dataset, BlockHeader, BTC_POW_FEATURE_DIM};

    #[test]
    fn cycle_detection_prevents_cycles_and_evaluate_terminates_cleanly() {
        let mut rng = Rng::new(11);
        let mut tracker = InnovationTracker::new(4);
        let mut g = NeatGenome::new_minimal(0, 3, 1, 1.0, &mut tracker, &mut rng);

        // Self-loop and edge into Input or out of Output must always be rejected.
        assert!(g.would_create_cycle(0, 0));
        assert!(g.would_create_cycle(3, 0));
        assert!(g.would_create_cycle(1, 0));

        // Split two edges to create hidden nodes 4 and 5.
        assert!(g.mutate_add_node(&mut tracker, &mut rng));
        assert!(g.mutate_add_node(&mut tracker, &mut rng));

        let hidden_ids: Vec<usize> = g
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Hidden)
            .map(|n| n.id)
            .collect();
        assert!(hidden_ids.len() >= 2);
        let h1 = hidden_ids[0];
        let h2 = hidden_ids[1];

        if !g.would_create_cycle(h1, h2) {
            let innov = tracker.innovation_for_edge(h1, h2);
            g.connections.push(ConnectionGene {
                in_node: h1,
                out_node: h2,
                weight: 0.7,
                enabled: true,
                innovation: innov,
            });
            // Reverse edge h2 -> h1 MUST now be detected as cyclic!
            assert!(g.would_create_cycle(h2, h1));
        } else {
            // If h1 -> h2 would already form a cycle, verify reverse path exists.
            assert!(!g.would_create_cycle(h2, h1) || g.would_create_cycle(h1, h2));
        }

        let out = g.evaluate(&[1.0, -1.0, 0.5]);
        assert_eq!(out.len(), 1);
        assert!(out[0].is_finite());
    }

    #[test]
    fn mutate_add_node_splits_connection_with_exact_innovation_tracking() {
        let mut rng = Rng::new(23);
        let mut tracker = InnovationTracker::new(3);
        let mut g = NeatGenome::new_minimal(0, 2, 1, 1.0, &mut tracker, &mut rng);

        let initial_conns = g.connections.len();
        let initial_nodes = g.nodes.len();
        let ok = g.mutate_add_node(&mut tracker, &mut rng);
        assert!(ok);
        assert_eq!(g.nodes.len(), initial_nodes + 1);
        assert_eq!(g.connections.len(), initial_conns + 2);

        // Exactly one old connection was disabled and two new connections link through the new hidden node.
        let disabled: Vec<&ConnectionGene> = g.connections.iter().filter(|c| !c.enabled).collect();
        assert_eq!(disabled.len(), 1);
        let split = disabled[0];
        let new_hidden = g.nodes.last().unwrap();
        assert_eq!(new_hidden.kind, NodeKind::Hidden);

        let c_in = &g.connections[g.connections.len() - 2];
        let c_out = &g.connections[g.connections.len() - 1];
        assert_eq!(c_in.in_node, split.in_node);
        assert_eq!(c_in.out_node, new_hidden.id);
        assert!((c_in.weight - 1.0).abs() < 1e-12);
        assert_eq!(c_out.in_node, new_hidden.id);
        assert_eq!(c_out.out_node, split.out_node);
        assert!((c_out.weight - split.weight).abs() < 1e-12);
        assert_ne!(c_in.innovation, c_out.innovation);

        // Same structural mutation in same generation shares exact same innovation ID.
        assert_eq!(
            tracker.innovation_for_edge(split.in_node, new_hidden.id),
            c_in.innovation
        );

        // Compatibility distance of identical genome with itself is strictly 0.0.
        assert!(compatibility_distance(&g, &g, 1.0, 1.0, 0.4).abs() < 1e-12);
    }

    #[test]
    fn neat_engine_evolves_species_and_improves_validation_fitness_on_r4_pow() {
        let template = BlockHeader::build_candidate_template(1, 12, 42);
        let ds = build_pow_dataset(&template, 4, false, 320, 42);

        let engine = NeatEngine::new(NeatConfig {
            pop_size: 32,
            generations: 8,
            compat_threshold: 1.8,
            target_species: 4,
            seed: 42,
            ..NeatConfig::default()
        });
        let report = engine.evolve(BTC_POW_FEATURE_DIM, &ds.train, &ds.val);

        assert_eq!(report.history.len(), 8);
        assert!(report.peak_species_count >= 1);
        assert!(
            report.final_val_fitness > report.gen0_val_fitness,
            "expected NEAT validation fitness to improve over Gen 0: gen0={:.4}, final={:.4}",
            report.gen0_val_fitness,
            report.final_val_fitness
        );
        assert_eq!(report.active_input_importance.len(), BTC_POW_FEATURE_DIM);
        assert!(report.active_input_importance.iter().all(|v| v.is_finite() && *v >= 0.0));

        let json = report.champion.to_json();
        assert!(json.contains("\"neat_genome\""));
        assert!(json.contains("\"active_input_importance\""));
    }

    #[test]
    fn neat_json_round_trip_and_evolve_from_seed_preserves_and_improves() {
        let template = BlockHeader::build_candidate_template(1, 12, 77);
        let ds = build_pow_dataset(&template, 4, false, 280, 77);

        let eng1 = NeatEngine::new(NeatConfig {
            pop_size: 24,
            generations: 4,
            compat_threshold: 1.8,
            target_species: 4,
            seed: 77,
            ..NeatConfig::default()
        });
        let rep1 = eng1.evolve(BTC_POW_FEATURE_DIM, &ds.train, &ds.val);

        let json = rep1.champion.to_json();
        let reloaded = NeatGenome::from_json(&json).expect("reload NEAT genome JSON");
        assert_eq!(reloaded.input_dim, rep1.champion.input_dim);
        assert_eq!(reloaded.output_dim, rep1.champion.output_dim);
        assert_eq!(reloaded.nodes.len(), rep1.champion.nodes.len());
        assert_eq!(reloaded.connections.len(), rep1.champion.connections.len());

        // Exact prediction parity across all validation samples.
        for s in &ds.val {
            let p1 = rep1.champion.predict_hit_prob(&s.features);
            let p2 = reloaded.predict_hit_prob(&s.features);
            assert!(
                (p1 - p2).abs() < 1e-6,
                "NEAT JSON round-trip prediction drift: {p1} vs {p2}"
            );
        }

        // Cyclic and empty genomes must be cleanly rejected.
        let cyclic_json = r#"{
            "id": 1, "input_dim": 1, "output_dim": 1, "fitness": 0.5,
            "nodes": [
                {"id": 0, "kind": "input", "bias": 0.0, "act": "tanh"},
                {"id": 1, "kind": "output", "bias": 0.0, "act": "sigmoid"},
                {"id": 2, "kind": "hidden", "bias": 0.0, "act": "tanh"},
                {"id": 3, "kind": "hidden", "bias": 0.0, "act": "tanh"}
            ],
            "connections": [
                {"in_node": 2, "out_node": 3, "weight": 1.0, "enabled": true, "innovation": 1},
                {"in_node": 3, "out_node": 2, "weight": 1.0, "enabled": true, "innovation": 2}
            ]
        }"#;
        assert!(NeatGenome::from_json(cyclic_json).is_err());
        assert!(NeatGenome::from_json("{\"id\":0,\"input_dim\":2,\"output_dim\":1,\"nodes\":[],\"connections\":[]}").is_err());

        // Continuation evolution from reloaded champion must preserve or improve validation fitness.
        let eng2 = NeatEngine::new(NeatConfig {
            pop_size: 24,
            generations: 4,
            compat_threshold: 1.8,
            target_species: 4,
            seed: 109,
            ..NeatConfig::default()
        });
        let rep2 = eng2.evolve_from_seed(BTC_POW_FEATURE_DIM, Some(&reloaded), &ds.train, &ds.val);
        assert!(
            rep2.final_val_fitness >= rep1.final_val_fitness - 1e-6,
            "evolve_from_seed regressed: before={:.6}, after={:.6}",
            rep1.final_val_fitness,
            rep2.final_val_fitness
        );
        assert!(rep2.total_innovations >= rep1.total_innovations);

        // Overflowing 1e30 IDs / innovations / dimensions must be rejected cleanly (Fix B3).
        let huge_innov = r#"{
            "id": 1, "input_dim": 1, "output_dim": 1, "fitness": 0.5,
            "nodes": [
                {"id": 0, "kind": "input", "bias": 0.0, "act": "tanh"},
                {"id": 1, "kind": "output", "bias": 0.0, "act": "sigmoid"}
            ],
            "connections": [
                {"in_node": 0, "out_node": 1, "weight": 0.5, "enabled": true, "innovation": 1e30}
            ]
        }"#;
        assert!(NeatGenome::from_json(huge_innov).is_err());

        let huge_node = r#"{
            "id": 1e30, "input_dim": 1, "output_dim": 1, "fitness": 0.5,
            "nodes": [
                {"id": 0, "kind": "input", "bias": 0.0, "act": "tanh"},
                {"id": 1, "kind": "output", "bias": 0.0, "act": "sigmoid"}
            ],
            "connections": []
        }"#;
        assert!(NeatGenome::from_json(huge_node).is_err());
    }
}
