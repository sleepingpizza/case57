# generate_unlabelled.py
import numpy as np
import pandapower as pp
import pandapower.networks as pn
import argparse
import random
import copy
from tqdm import tqdm

def load_network(case_name='case14'):
    if case_name == 'case14': return pn.case14()
    return pn.case14()

def sample_loads(
    net,
    load_scale_range=(0.6, 1.6),
    gen_perturbation=0.5,
    gen_vm_perturb_range=(0.9, 1.1),
    add_sgen_prob=0.08,
    sgen_q_range=(-0.5, 0.8)
):
    for _, load in net.load.iterrows():
        scale_factor = random.uniform(*load_scale_range)
        net.load.at[load.name, 'p_mw'] *= scale_factor
        net.load.at[load.name, 'q_mvar'] *= scale_factor

    for _, gen in net.gen.iterrows():
        perturb_p = random.uniform(1 - gen_perturbation, 1 + gen_perturbation)
        net.gen.at[gen.name, 'p_mw'] *= perturb_p

        if 'vm_pu' in net.gen.columns:
            net.gen.at[gen.name, 'vm_pu'] = random.uniform(*gen_vm_perturb_range)

    for b in net.bus.index:
        if random.random() < add_sgen_prob:
            q = random.uniform(*sgen_q_range)
            pp.create_sgen(net, bus=int(b), p_mw=0.0, q_mvar=q)

def compute_specified_injections(net):
    p_spec = np.zeros(len(net.bus))
    q_spec = np.zeros(len(net.bus))

    for _, load in net.load.iterrows():
        p_spec[load.bus] -= load.p_mw
        q_spec[load.bus] -= load.q_mvar

    for _, sgen in net.sgen.iterrows():
        p_spec[sgen.bus] += sgen.p_mw
        q_spec[sgen.bus] += sgen.q_mvar if "q_mvar" in net.sgen.columns else 0

    for _, gen in net.gen.iterrows():
        p_spec[gen.bus] += gen.p_mw
        q_spec[gen.bus] += gen.q_mvar if "q_mvar" in net.gen.columns else 0

    return np.column_stack((p_spec / net.sn_mva, q_spec / net.sn_mva))

# --- CRITICAL FIX: 3-COLUMN FORMAT (Must match generate_data_new.py) ---
def prepare_tokens(dataset, net):
    num_samples, num_buses, ncols = dataset.shape
    
    # 1. Map Bus Types to Scalars (0.0, 1.0, 2.0)
    bus_type_raw = net.bus['type']
    bus_type_vals = np.zeros(num_buses, dtype=float)
    
    if np.issubdtype(bus_type_raw.dtype, np.integer):
        # 0=PQ, 1=PV, 2=SLACK/REF
        int_map = {0: 0.0, 1: 1.0, 2: 2.0, 3: 2.0}
        for i, t in enumerate(bus_type_raw):
            bus_type_vals[i] = int_map.get(int(t), 0.0)
    else:
        for i, t in enumerate(bus_type_raw):
            s = str(t).upper()
            if 'PV' in s: val = 1.0
            elif any(k in s for k in ['SLACK', 'REF', 'SWING']): val = 2.0
            else: val = 0.0
            bus_type_vals[i] = val

    # 2. Force Token Dimension = 3 (P, Q, Type)
    token_dim = 3  
    X_tokens = np.zeros((num_samples, num_buses, token_dim), dtype=float)
    Y_targets = np.zeros((num_samples, num_buses, 2), dtype=float)

    for i in range(num_samples):
        sample = dataset[i]
        P_spec = sample[:, 0]
        Q_spec = sample[:, 1]
        
        # Handle missing targets for unlabeled data
        if sample.shape[1] >= 4:
            Vmag = sample[:, 2]
            Vang = sample[:, 3]
        else:
            Vmag = np.zeros(num_buses)
            Vang = np.zeros(num_buses)

        # STACK AS [P, Q, TYPE_SCALAR] -> Shape [N, Buses, 3]
        X_sample = np.concatenate([P_spec[:, None], Q_spec[:, None], bus_type_vals[:, None]], axis=1)
        Y_sample = np.stack([Vmag, Vang], axis=1)

        X_tokens[i] = X_sample
        Y_targets[i] = Y_sample

    return X_tokens, Y_targets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--output_path", type=str, default="data/unlabeled_10k.npz")
    parser.add_argument("--case", type=str, default="case14")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)

    base_net = load_network(args.case)
    dataset = []
    
    print(f"Generating {args.num_samples} unlabeled samples ({args.case})...")
    
    for _ in tqdm(range(args.num_samples)):
        net = copy.deepcopy(base_net)
        sample_loads(net)
        
        # Compute Inputs
        pq = compute_specified_injections(net)
        
        # Dummy targets
        dummy_v_theta = np.zeros((len(net.bus), 2))
        sample_data = np.hstack([pq, dummy_v_theta])
        dataset.append(sample_data)
        
    dataset = np.array(dataset)
    
    # Process using 3-COLUMN logic
    X, Y = prepare_tokens(dataset, base_net)
    
    import os
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    np.savez_compressed(args.output_path, X_tokens=X, Y_targets=Y)
    print(f"Saved {len(X)} unlabeled samples to {args.output_path}")
    print(f"X Shape: {X.shape} (MUST BE [N, B, 3])")

if __name__ == "__main__":
    main()