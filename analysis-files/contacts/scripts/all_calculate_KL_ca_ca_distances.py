import numpy as np
import mdtraj as md
import matplotlib.pyplot as plt
from scipy.special import kl_div

base_dir ='/export/home/WG-shahlo/projects/KPC/simulations_noTag/'
base_dirs = [f'{base_dir}', f'{base_dir}',
             f'{base_dir}', f'{base_dir}',
             f'{base_dir}']
system_names = ['KPC2_WT','KPC2_T243M',
                'KPC3_WT','KPC3_T243M',
                'KPC14_WT']
eq_probs = []
for i in range(len(system_names)):
    # Load in the eq probs
    eqs = np.load(f'{base_dirs[i]}{system_names[i]}/eq_probs_msm_100.npy')
    # save the eq probs
    eq_probs.append(eqs)

contacts = np.load('../data/all_systems_contacts_computed_values_raw_CA_CA.npy', allow_pickle=True)

system_indWT = 2 # WT
system_indM  = 3 # mutant (refer to as MT or M)

kl_divergence_values = []
kl_divergence_resi_pairs = []

print(f'{system_names[system_indWT]} vs {system_names[system_indM]} | number of pairs is: {len(contacts[system_indWT][0][0])} and {len(contacts[system_indM][0][0])}')

pdb_WT = md.load(f'{base_dirs[system_indWT]}{system_names[system_indWT]}/FAST_RMSD/msm/prot_masses.pdb')
pdb_M  = md.load(f'{base_dirs[system_indM]}{system_names[system_indM]}/FAST_RMSD/msm/prot_masses.pdb')

for pair_ind in range(len(contacts[system_indWT][0][0])):
    names=[]
    for i in range(2):
        resi_index = contacts[system_indWT][1][pair_ind][i]
        #print(resi_index)
        names.append(pdb_WT.top.atom(pdb_WT.top.select(f'resid {resi_index} and name CA')[0]).residue)
    #print(names)

    data_WT = contacts[system_indWT][0][:,pair_ind]
    data_M  = contacts[system_indM][0][:,pair_ind]

    bins = np.histogram(np.hstack((data_WT, data_M)), bins=50)[1] # Get the bin edges

    # WT
    bins_outline_counts_WT, bin_edges = np.histogram(data_WT, bins, weights=eq_probs[system_indWT])#, edgecolor='k', alpha=0.7, label=f'KPC2 WT')
    bins_outline_midpoints_WT = (bin_edges[:-1] + bin_edges[1:]) / 2

    # Mutant
    bins_outline_counts_MT, bin_edges = np.histogram(data_M,  bins, weights=eq_probs[system_indM])#, edgecolor='k', alpha=0.5, label='KPC2 T243M')
    bins_outline_midpoints_MT = (bin_edges[:-1] + bin_edges[1:]) / 2

    # before KL div: adjust bin counts. Add a really really small number to any '0' values
    adjusted_counts_WT = []
    adjusted_counts_MT = []
    for i in range(50):
        if bins_outline_midpoints_WT[i] == bins_outline_midpoints_MT[i]:
            if bins_outline_counts_WT[i] != 0:
                 adjusted_counts_WT.append(bins_outline_counts_WT[i])
            if bins_outline_counts_WT[i] == 0:
                adjusted_counts_WT.append(bins_outline_counts_WT[i]+0.000000000000000000001)
            if bins_outline_counts_MT[i] != 0:
                adjusted_counts_MT.append(bins_outline_counts_MT[i])
            if bins_outline_counts_MT[i] == 0:
                adjusted_counts_MT.append(bins_outline_counts_MT[i]+0.000000000000000000001)
        # print(sum(adjusted_counts_WT), sum(adjusted_counts_MT))

    WT_values = adjusted_counts_WT[0]
    MT_values = adjusted_counts_MT[0]
    kl_divergence = kl_div(WT_values, MT_values).sum()        
    kl_divergence_values.append(kl_divergence)
    kl_divergence_resi_pairs.append(names)
    if kl_divergence > 2:
        print("KL Divergence:", kl_divergence, '| resi pair:', names)

np.save(f'../data/all_kl_divergence_values_{system_names[system_indWT]}_vs_{system_names[system_indM]}_CA_CA', kl_divergence_values)
np.save(f'../data/all_kl_divergence_resi_pairs_{system_names[system_indWT]}_vs_{system_names[system_indM]}_CA_CA', kl_divergence_resi_pairs)
