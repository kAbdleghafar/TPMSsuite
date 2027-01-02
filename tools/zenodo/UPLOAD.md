# Putting the large result files on Zenodo (owner only)

Done on 2027-01-02: [10.5281/zenodo.25908563](https://doi.org/10.5281/zenodo.25908563), all six files compared with the checksums here. The steps, for the next time:

1. Build the files to upload. They are made from a fixed commit and compared with the checksum list:

   ```bash
   python tools/zenodo/pack.py zenodo_upload
   ```

2. On zenodo.org open the data record and choose *New version* (the first time it was *New upload*). **Never make it a version of the TPMSsuite
   software.** Add all six files in `zenodo_upload`.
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
5. Only then are the files taken out of the branch, and `DOI` and `URL` in `stored.py` changed to the new record.
   The history of the repository keeps the old copies; a fresh full clone does not get smaller.
