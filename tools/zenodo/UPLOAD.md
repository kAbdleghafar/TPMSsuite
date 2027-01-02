# Putting the large result files on Zenodo (owner only)

1. Build the files to upload. They are made from a fixed commit and compared with the checksum list:

   ```bash
   python tools/zenodo/pack.py zenodo_upload
   ```

2. On zenodo.org choose *New upload*. **Make a new record, not a new version of the TPMSsuite software.** Add all six files in `zenodo_upload`.
3. Fill in the form:

   | Field | Entry |
   |---|---|
   | Resource type | Dataset |
   | Title | TPMSsuite: stored results of melt-flow, printing and microstructure simulations |
   | Creator | as in `CITATION.cff`, with the ORCID |
   | Description | the text of `README.md` in this folder |
   | License | Creative Commons Attribution 4.0 (usual for data; your choice) |
   | Keywords | laser powder bed fusion, keyhole, melt pool, gyroid, residual stress, lattice Boltzmann, Ti-6Al-4V |
   | Related work | *Is compiled by*: 10.5281/zenodo.24789446 (software, all versions) |

4. Publish. A published record and its DOI are meant to stay for good, so look through the preview first.
5. Only then are the files taken out of the branch: the DOI goes into the documentation, and scripts that need a file say where to get it.
   The history of the repository keeps the old copies; a fresh full clone does not get smaller.
