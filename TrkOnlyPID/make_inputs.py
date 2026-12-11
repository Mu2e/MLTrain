import ROOT

def skim_tree_chain(file_list_path, input_tree_name, output_file_path, max_files):
    # input file list
    chain = ROOT.TChain(input_tree_name)

    nfiles = 0
    with open(file_list_path, 'r') as f:
        for line in f:
            file_path = line.strip()
            if file_path and not file_path.startswith("#"):
                print(f'Adding file {file_path}')
                chain.Add(file_path)
                nfiles += 1
                if max_files > 0 and nfiles >= max_files: break

    entries = chain.GetEntries()
    if entries == 0:
        print("Error: No entries found or files could not be opened.")
        return
    print(f'Input {nfiles} files for a total of {entries} entries')

    # Drop branches that aren't needed
    if chain.GetBranch("trkhitscalibs"  ): chain.SetBranchStatus("trkhitscalibs"    , 0)
    if chain.GetBranch("trkhitsmc"      ): chain.SetBranchStatus("trkhitsmc"        , 0)
    if chain.GetBranch("trkhits"        ): chain.SetBranchStatus("trkhits"          , 0)
    if chain.GetBranch("trkmats"        ): chain.SetBranchStatus("trkmats"          , 0)
    if chain.GetBranch("trksegpars_ch"  ): chain.SetBranchStatus("trksegpars_ch"    , 0)
    if chain.GetBranch("trksegpars_kl"  ): chain.SetBranchStatus("trksegpars_kl"    , 0)
    if chain.GetBranch("calohits"       ): chain.SetBranchStatus("calohits*"        , 0)
    if chain.GetBranch("calodigis"      ): chain.SetBranchStatus("calodigis"        , 0)
    if chain.GetBranch("calorecodigis"  ): chain.SetBranchStatus("calorecodigis"    , 0)
    if chain.GetBranch("crvcoincmcplane"): chain.SetBranchStatus("crvcoincmcplane"  , 0)


    # Create the new output file and clone the chain structure
    # CloneTree(entries) copies all entries, but only the active (status 1) branches
    new_file = ROOT.TFile.Open(output_file_path, "RECREATE")
    top_dir = new_file.mkdir('EventNtuple')
    top_dir.cd()
    new_tree = chain.CloneTree(entries)

    # Save the new tree and close files
    new_tree.Write("", ROOT.TObject.kOverwrite)
    new_file.Close()
    
    print(f"Successfully processed chain. Output saved to {output_file_path}")

# Run the function
if __name__ == "__main__":
    skim_tree_chain("nts.mu2e.FlatMuMinusMix1BB.MDC2025be_best_v2_0.root.files", "EventNtuple/ntuple", "nts.flatmu_v2_0.root", 50)
    skim_tree_chain("nts.mu2e.FlateMinusMix1BB.MDC2025be_best_v2_0.root.files" , "EventNtuple/ntuple", "nts.flate_v2_0.root" , 50)
