import numpy as np
import mdtraj as md
import matplotlib.pyplot as plt
from scipy.special import kl_div
system_names = ['KPC2_WT','KPC2_T243M','KPC3_WT','KPC3_T243M','KPC14_WT']
contacts = np.load(f'../data/all_systems_contacts_computed_values_raw.npy', allow_pickle=True)

# import equilibrium values + cluster centers
n_bins = 50
base_dir ='/export/home/WG-shahlo/projects/KPC/simulations_noTag/'
system_names = ['KPC2_WT','KPC2_T243M',
                'KPC3_WT','KPC3_T243M',
                'KPC14_WT']
eq_probs = []
for i in range(len(system_names)):
    # Load and save the eq probs
    eq_probs.append(np.load(f'{base_dir}{system_names[i]}/eq_probs_msm_100.npy'))

def get_contacts_index(system_ind, two_resis):
    '''
    Will output the pair index for whatever two resis you list. 
    This will allow you to get the distance values for the given 
    2 resis from the contacts numpy file.
    '''
    #print(f'Getting contacts index for {system_names[system_ind]} ...')
    pdb = md.load(f'{base_dir}{system_names[system_ind]}/FAST_RMSD/msm/prot_masses.pdb')
    atom1_ind_CA = pdb.top.select(f'protein and residue {two_resis[0]} and name CA')[0]
    atom2_ind_CA = pdb.top.select(f'protein and residue {two_resis[1]} and name CA')[0]
    resi1_ind = pdb.top.atom(atom1_ind_CA).residue.index
    resi2_ind = pdb.top.atom(atom2_ind_CA).residue.index
    resi_inds_both = np.sort([resi1_ind, resi2_ind])
    resi_describe_both = [str(pdb.top.atom(atom1_ind_CA).residue), str(pdb.top.atom(atom2_ind_CA).residue)]
    counter = []
    for i in range(len(contacts[system_ind][1])):
        if contacts[system_ind][1][i][0] == resi1_ind and contacts[system_ind][1][i][1] == resi2_ind:
                counter.append(i)
    if len(counter) == 1:
        contacts_ind = counter[0]
    #    print('\t Contacts index is', contacts_ind, f'| Resis are {resi_describe_both}')
    if len(counter) != 1:
        print('ERROR')
    #print('contacts ind: ', contacts_ind)
    return resi_inds_both, resi_describe_both, contacts_ind


def contacts_distribution_all_binned(contacts, contacts_inds):

    data_all = [contacts[0][0][:,contacts_inds[0]],
                contacts[1][0][:,contacts_inds[1]],
                contacts[2][0][:,contacts_inds[2]],
                contacts[3][0][:,contacts_inds[3]],
                contacts[4][0][:,contacts_inds[4]]]
    raw_bin_counts = []
    raw_bin_midpoints = []
    bins = np.histogram(np.hstack((data_all)), bins=n_bins)[1] # Get the bin edges
    for i in range(0,5):
        bins_outline_counts_, bin_edges = np.histogram(data_all[i], bins, weights=eq_probs[i])#, edgecolor='k', alpha=0.7, label=f'KPC2 WT')
        bins_outline_midpoints = (bin_edges[:-1] + bin_edges[1:]) / 2
        raw_bin_counts.append(bins_outline_counts_)
        raw_bin_midpoints.append(bins_outline_midpoints)
    return raw_bin_counts, raw_bin_midpoints
def pre_KL_div_adjustment(raw_bin_counts_ref, raw_bin_counts_compare, raw_bin_midpoints_ref, raw_bin_midpoints_compare):
    adjusted_counts_ref   = []
    adjusted_counts_compare=[]
    for i in range(50):
        if raw_bin_midpoints_ref[i] == raw_bin_midpoints_compare[i]:
            if raw_bin_counts_ref[i] != 0:
                adjusted_counts_ref.append(raw_bin_counts_ref[i])
            if raw_bin_counts_ref[i] == 0:
                adjusted_counts_ref.append(raw_bin_counts_ref[i]+0.000000000000000000001)
            if raw_bin_counts_compare[i] != 0:
                adjusted_counts_compare.append(raw_bin_counts_compare[i])
            if raw_bin_counts_compare[i] == 0:
                adjusted_counts_compare.append(raw_bin_counts_compare[i]+0.000000000000000000001)
        if raw_bin_midpoints_ref[i] != raw_bin_midpoints_compare[i]:
            return 'ERROR'
    return adjusted_counts_ref, adjusted_counts_compare
def KL_div(adjusted_counts_ref, adjusted_counts_compare):
    ref_values = adjusted_counts_ref
    compare_values = adjusted_counts_compare
    KL_div_value = kl_div(ref_values, compare_values).sum()
    return KL_div_value
def all_steps(two_resis):
    contacts_inds = []
    resi_describe_both_list = []
    for system_ind in range(0,5):
        resi_inds_both, resi_describe_both, contacts_ind = get_contacts_index(system_ind, two_resis)
        contacts_inds.append(contacts_ind)
        resi_describe_both_list.append(resi_describe_both)
    #print(resi_describe_both_list)
    raw_bin_counts, raw_bin_midpoints = contacts_distribution_all_binned(contacts, contacts_inds)
    ref_ind = 0
    KL_div_values = []
    pairs_describe = []
    for system_compare_ind in [1,2,4]:
        pairs_describe.append([[system_names[ref_ind], system_names[system_compare_ind]],[resi_describe_both_list[0], resi_describe_both_list[system_compare_ind]]])
        adjusted_counts_ref, adjusted_counts_compare = pre_KL_div_adjustment(raw_bin_counts[ref_ind], raw_bin_counts[system_compare_ind],
                              raw_bin_midpoints[ref_ind], raw_bin_midpoints[system_compare_ind])
        KL_div_value = KL_div(adjusted_counts_ref, adjusted_counts_compare)
        KL_div_values.append(KL_div_value)
    pairs_describe.append([[system_names[2], system_names[3]],[resi_describe_both_list[2], resi_describe_both_list[3]]])
    adjusted_counts_ref, adjusted_counts_compare = pre_KL_div_adjustment(raw_bin_counts[2], raw_bin_counts[3],
                                                                        raw_bin_midpoints[2], raw_bin_midpoints[3])
    KL_div_value = KL_div(adjusted_counts_ref, adjusted_counts_compare)
    KL_div_values.append(KL_div_value)
    return KL_div_values, pairs_describe
pdb = md.load(f'{base_dir}{system_names[0]}/FAST_RMSD/msm/prot_masses.pdb')

prot_ind_CA = pdb.top.select(f'protein and name CA')
protein_indices = []
for i in prot_ind_CA:
    full_str = str(pdb.top.atom(i).residue)[3:]
    #full_str = str(pdb.top.atom(i).residue.index)
    integer_val = int(full_str)
    protein_indices.append(integer_val)

print(len(protein_indices))
protein_indices.remove(242)
protein_indices.remove(243)
print(len(protein_indices))

KL_div_values_KPC2_KPC2T243M = []
KL_div_values_KPC2_KPC3 = []
KL_div_values_KPC2_KPC14 = []
KL_div_values_KPC3_KPC3T243M = []

KL_div_pairs_KPC2_KPC2T243M = []
KL_div_pairs_KPC2_KPC3 = []
KL_div_pairs_KPC2_KPC14 = []
KL_div_pairs_KPC3_KPC3T243M = []


p1 = 195
p2 = 260
part = '3'

print(f'part: {part} | {p1} to {p2}')

for i in protein_indices[p1:p2]:
    for j in protein_indices:
        if i < j-2:
            KL_div_values, pairs_describe = all_steps([i, j])
            KL_div_values_KPC2_KPC2T243M.append(KL_div_values[0])
            KL_div_values_KPC2_KPC3.append(KL_div_values[1])
            KL_div_values_KPC2_KPC14.append(KL_div_values[2])
            KL_div_values_KPC3_KPC3T243M.append(KL_div_values[3])
            KL_div_pairs_KPC2_KPC2T243M.append(pairs_describe[0])
            KL_div_pairs_KPC2_KPC3.append(pairs_describe[1])
            KL_div_pairs_KPC2_KPC14.append(pairs_describe[2])
            KL_div_pairs_KPC3_KPC3T243M.append(pairs_describe[3])

np.save(f'../data/KL_all_binned/part{part}_KL_div_values_KPC2_KPC2T243M.npy',  KL_div_values_KPC2_KPC2T243M)
np.save(f'../data/KL_all_binned/part{part}_KL_div_values_KPC2_KPC3.npy',       KL_div_values_KPC2_KPC3)
np.save(f'../data/KL_all_binned/part{part}_KL_div_values_KPC2_KPC14.npy',      KL_div_values_KPC2_KPC14)
np.save(f'../data/KL_all_binned/part{part}_KL_div_values_KPC3_KPC3T243M.npy',  KL_div_values_KPC3_KPC3T243M)
np.save(f'../data/KL_all_binned/part{part}_KL_div_pairs_KPC2_KPC2T243M.npy',  np.array(KL_div_pairs_KPC2_KPC2T243M, dtype=object))
np.save(f'../data/KL_all_binned/part{part}_KL_div_pairs_KPC2_KPC3.npy',       np.array(KL_div_pairs_KPC2_KPC3, dtype=object))
np.save(f'../data/KL_all_binned/part{part}_KL_div_pairs_KPC2_KPC14.npy',      np.array(KL_div_pairs_KPC2_KPC14, dtype=object))
np.save(f'../data/KL_all_binned/part{part}_KL_div_pairs_KPC3_KPC3T243M.npy',  np.array(KL_div_pairs_KPC3_KPC3T243M, dtype=object))



