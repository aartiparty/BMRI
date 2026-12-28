export default function AboutPage() {
  return (
    <div className="page">
      <article className="prose">
        <h1>About BMRI</h1>
        <p className="lede">
          BMRI is a research prototype by Aarti Raju for measuring treated brain tumors on MRI, scan after scan, with
          a clinician involved at every step.
        </p>
        <p>
          For a person living with glioma, follow-up care comes down to one question asked every few months: has
          anything changed since the last scan? Answering it well is harder than it sounds. A treated tumor is
          irregular, wraps around the space left by surgery and extends into the surrounding tissue, so judging change
          by eye, or with two lines drawn on a single slice, can miss a great deal. BMRI measures the whole lesion in
          three dimensions and is explicit about where its measurements may be wrong.
        </p>

        <h2>What it does</h2>
        <p>
          On each post-treatment MRI, BMRI outlines four regions: enhancing tissue, the non-enhancing tumor core, the
          FLAIR-bright zone surrounding the tumor, and the resection cavity. Alongside the outlines it shows an
          uncertainty map, so that a reviewer knows where to look first. The reviewer can correct the outlines in the
          browser and sign off by name; the original AI outline is always kept, so every correction remains visible.
          Signed-off scans form a volume timeline for each patient, marked with surgery, radiotherapy and recorded
          progression, and for the demo patients that timeline can be compared directly with the dataset's expert
          outlines.
        </p>

        <h2>How well it works so far</h2>
        <p>
          On 41 patients held out from training (120 scans), the model's whole-lesion outlines agreed closely with the
          expert outlines (Dice 0.85, 95% CI 0.81 to 0.89), and it identified the direction of whole-lesion change
          between consecutive scans correctly in 77 of 79 intervals. Smaller regions are harder: enhancing tissue
          scored 0.65 and the non-enhancing core 0.32. In the eight IDH-mutant patients of the test set, where
          enhancing tissue is typically tiny, the enhancing-tissue outlines were considerably less reliable, which is
          an exploratory but important signal for future validation.
        </p>

        <h2>What it does not do</h2>
        <p>
          BMRI cannot distinguish growing tumor from treatment effects such as pseudoprogression; it measures, and
          clinicians interpret. It has not yet been tested on independent hospital data, since every result so far
          comes from held-out patients of a single public dataset. It expects scans that are already skull-stripped
          and aligned, and it does not yet read raw hospital DICOM studies. It is a research prototype, not a medical
          device, and is not intended for patient care.
        </p>

        <h2>Data and acknowledgements</h2>
        <p>
          The model was trained on, and the demo shows, scans from <strong>MU-Glioma-Post</strong>, the University of
          Missouri post-operative glioma dataset, shared through The Cancer Imaging Archive under a CC BY 4.0 licence
          (DOI 10.7937/7K9K-3C83). Every patient in the demo was held out of training, so the model sees them here for
          the first time. BMRI is built with PyTorch, FastAPI, React and NiiVue, and its outline labels follow the
          BraTS 2024 post-treatment glioma challenge.
        </p>
      </article>
    </div>
  );
}
