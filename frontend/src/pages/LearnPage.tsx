import { useEffect } from "react";
import { DEFAULT_LABELS } from "../api";

const SECTIONS = [
  { id: "why", title: "Why follow a tumor over time" },
  { id: "sequences", title: "What each MRI sequence shows" },
  { id: "compartments", title: "The four outlined regions" },
  { id: "not-tumor", title: "An outline is not proof of tumor" },
  { id: "idh", title: "Why molecular type matters" },
  { id: "regions", title: "Why location matters" },
  { id: "ai", title: "How the model works" },
  { id: "uncertainty", title: "Uncertainty and human review" },
];

export default function LearnPage({ section }: { section?: string }) {
  useEffect(() => {
    if (section) document.getElementById(section)?.scrollIntoView({ block: "start" });
  }, [section]);

  return (
    <div className="page learn">
      <aside className="toc" aria-label="On this page">
        <ol>
          {SECTIONS.map((s) => (
            <li key={s.id}><a href={`#/learn/${s.id}`}>{s.title}</a></li>
          ))}
        </ol>
      </aside>

      <article className="prose">
        <h1>The brain, the tumor and the model</h1>
        <p className="lede">
          This page explains what BMRI measures, what those measurements mean biologically, and where they stop
          being reliable. It is written for a general reader; no medical background is assumed.
        </p>

        <section id="why">
          <h2>Why follow a tumor over time</h2>
          <p>
            Gliomas are tumors that grow from the brain's glial cells. Unlike many tumors they don't have a clean
            edge: tumor cells infiltrate along white-matter tracts into brain tissue that looks normal. Surgery can
            remove the visible bulk, but rarely every cell, so after surgery, radiotherapy and chemotherapy, patients
            have MRI scans every few months for years.
          </p>
          <p>
            Each scan answers one question: is this getting bigger, smaller, or staying the same? Today that's
            often judged by eye or with two perpendicular diameters on a single slice. Gliomas after treatment are
            irregular, though, wrapped around a surgical cavity and spread through several regions, so a full 3D
            volume captures change that two lines can miss. The RANO 2.0 response criteria allow volumetric
            measurement for exactly this reason. Outlining every scan by hand, however, takes far too long for routine
            care, and closing that gap is the purpose of BMRI.
          </p>
        </section>

        <section id="sequences">
          <h2>What each MRI sequence shows</h2>
          <p>
            MRI doesn't take one picture. It measures how hydrogen nuclei, mostly in water and fat, relax after a
            radio pulse, and different timing settings make different tissues bright. BMRI uses four standard
            sequences from the same visit:
          </p>
          <dl className="defs">
            <dt>T1</dt>
            <dd>The anatomical reference. White matter, rich in fatty myelin, appears brighter than grey matter, and fluid is dark.</dd>
            <dt>T1 with contrast (T1c)</dt>
            <dd>
              The same scan after a gadolinium injection. Healthy brain blood vessels form a tight blood-brain barrier
              that keeps gadolinium out. Aggressive tumor tissue builds leaky vessels, so contrast seeps in and lights
              those areas up.
            </dd>
            <dt>T2</dt>
            <dd>Water appears bright, which shows fluid-filled spaces such as cysts, the resection cavity and swelling.</dd>
            <dt>FLAIR</dt>
            <dd>
              A T2-weighted scan with the signal from free fluid suppressed. The cavity and the ventricles go dark,
              so water bound up in abnormal tissue (edema, infiltrating tumor, scarring) stands out.
            </dd>
          </dl>
          <p>The model reads all four sequences together as four input channels, much as a radiologist compares them side by side.</p>
        </section>

        <section id="compartments">
          <h2>The four outlined regions</h2>
          <p>BMRI uses the label scheme of the BraTS 2024 post-treatment glioma challenge:</p>
          <ul className="label-defs">
            {DEFAULT_LABELS.map((l) => (
              <li key={l.key}>
                <span className="swatch" style={{ background: `rgb(${l.color.join(",")})` }} />
                <div>
                  <strong>{l.name} ({l.key})</strong>
                  <p>{{
                    NETC: "Abnormal tissue in the tumor core that doesn't take up contrast. It can include necrosis (dead tissue) and lower-grade tumor.",
                    SNFH: "The FLAIR-bright zone around the core. It mixes edema, infiltrating tumor cells, scarring (gliosis) and treatment effects, and MRI alone can't separate them.",
                    ET: "Tissue that brightens after contrast because the blood-brain barrier there is broken. Often the most active tumor, but not always (see below).",
                    RC: "The space left by surgery, usually filled with fluid. It's measured separately so the hole isn't counted as tumor.",
                  }[l.key as "NETC" | "SNFH" | "ET" | "RC"]}</p>
                </div>
              </li>
            ))}
          </ul>
          <p>
            Two combined measurements are shown too: the <strong>tumor core</strong> (non-enhancing core plus enhancing
            tissue) and the <strong>whole lesion</strong> (core plus FLAIR hyperintensity, without the cavity).
          </p>
        </section>

        <section id="not-tumor">
          <h2>An outline is not proof of tumor</h2>
          <p>
            Every outline marks an MRI abnormality, not a confirmed biological cause. The main trap is
            <em> pseudoprogression</em>: in the months after chemoradiation, inflammation and vessel injury can make
            enhancement grow even when the treatment is working. Later on, radiation necrosis can look like tumor too.
            A bigger enhancing volume can mean growing tumor, treatment effect, or both.
          </p>
          <p>
            That's why BMRI only reports volumes and never labels a scan as progression. Telling these apart needs
            treatment timing, symptoms, steroid dose, follow-up scans and sometimes advanced imaging (perfusion,
            diffusion) or biopsy, all judged by clinicians.
          </p>
        </section>

        <section id="idh">
          <h2>Why molecular type matters</h2>
          <p>
            Since the 2021 WHO classification, gliomas are defined by their genetics as well as how they look under
            the microscope. A mutation in the <strong>IDH</strong> gene separates IDH-mutant astrocytoma from
            IDH-wildtype glioblastoma, which behave very differently. An IDH-mutant astrocytoma is graded 4 if it shows
            necrosis or microvascular proliferation, or carries a homozygous deletion of <strong>CDKN2A/B</strong>.
          </p>
          <p>
            This matters for measurement because IDH-mutant tumors often enhance less, so much of the disease lives in
            the non-enhancing and FLAIR regions that simple enhancement-based measures ignore. RANO 2.0 recognizes the
            importance of non-enhancing disease in some IDH-mutant tumors. A tool that measures every compartment over
            time fits that need, but its accuracy has to be checked separately in each molecular group, because doing
            well on one group does not automatically carry over to another. BMRI's own test results show this: in the
            IDH-mutant patients of the test set, the whole lesion was tracked about as accurately as in other patients,
            but outlines of the very small enhancing regions were far less reliable.
          </p>
        </section>

        <section id="regions">
          <h2>Why location matters</h2>
          <p>
            Ten milliliters of tumor can be silent in one place and devastating in another. Brain function is
            organized by region: the precentral gyrus controls movement on the opposite side of the body, areas in
            the dominant frontal and temporal lobes support language, and the occipital lobe processes vision.
            Surgeons and radiation oncologists plan around these areas, and new deficits often track the regions a
            tumor reaches.
          </p>
          <p>
            Because the scans in this dataset are registered to a standard brain template (SRI24), BMRI can look up
            which regions of a brain atlas the lesion overlaps, and by how much, scan by scan, whenever an atlas is
            supplied. That turns “the lesion grew 4 mL” into “the lesion
            grew 4 mL, mostly into the left superior temporal region.”
          </p>
          <p>
            This is an approximation. Tumors push and distort the brain (mass effect), an atlas describes an average
            brain rather than a particular patient's, and function varies between people. The region table is a guide for
            attention, not a functional map.
          </p>
        </section>

        <section id="ai">
          <h2>How the model works</h2>
          <p>
            BMRI uses a 3D <strong>U-Net</strong>, a convolutional neural network built for segmentation. It reads small
            3D blocks of the four sequences and assigns every voxel (3D pixel) to background or one of the four regions.
          </p>
          <figure className="unet">
            <svg viewBox="0 0 560 190" role="img" aria-label="Diagram of a U-Net: an encoder narrows the image while adding features, a decoder widens it back, and skip connections join matching levels">
              {[0, 1, 2, 3].map((i) => {
                const h = 120 - i * 26, y = 20 + i * 13, xl = 20 + i * 58, xr = 520 - i * 58 - 24;
                return (
                  <g key={i}>
                    <rect x={xl} y={y} width={24 + i * 4} height={h} rx="3" className="u-enc" />
                    <rect x={xr - i * 4} y={y} width={24 + i * 4} height={h} rx="3" className="u-dec" />
                    <line x1={xl + 28 + i * 4} y1={y + h / 2} x2={xr - i * 4 - 4} y2={y + h / 2} className="u-skip" />
                  </g>
                );
              })}
              <rect x="252" y="72" width="56" height="42" rx="3" className="u-mid" />
              <text x="20" y="172" className="u-txt">4 MRI sequences in</text>
              <text x="540" y="172" textAnchor="end" className="u-txt">region per voxel out</text>
              <text x="280" y="140" textAnchor="middle" className="u-txt">most abstract features</text>
            </svg>
            <figcaption>
              The encoder (left) shrinks the image while learning more and more abstract features. The decoder (right)
              rebuilds full resolution. Skip connections (dashed) carry fine detail across so boundaries stay sharp.
            </figcaption>
          </figure>
          <p>
            Convolutional networks have a neuroscience origin. Hubel and Wiesel's discovery that neurons in the visual
            cortex respond to simple features like oriented edges, and that later areas combine them into more complex
            patterns, inspired Fukushima's neocognitron, an ancestor of modern convolutional networks. A U-Net's encoder
            follows the same idea: early layers detect edges and intensity changes, and deeper layers combine them into
            shapes like a ring of enhancement around a necrotic core. The analogy is loose. Real cortex has feedback
            connections everywhere and learns very differently, but the layered build-up of features is the shared idea.
          </p>
          <p>
            The model was trained on MU-Glioma-Post, a public dataset of post-treatment glioma MRI with outlines refined
            by neuroradiologists. The data were split by patient, so no one whose scans were used in training appears in
            the test set.
          </p>
        </section>

        <section id="uncertainty">
          <h2>Uncertainty and human review</h2>
          <p>
            Every prediction comes with an uncertainty map. BMRI runs the model on the original scan and on three
            mirrored copies, averages the results, and measures how much they disagree (the entropy of the averaged
            prediction). Where all four agree, the map is dark. Where they disagree, often at fuzzy boundaries,
            small enhancing spots or near the cavity, it glows.
          </p>
          <p>
            The map is a guide to where a reviewer should look first. Nothing counts toward the timeline as checked until a named
            reviewer approves or corrects the outlines and signs off. The original AI outline is always kept next to
            the reviewed one, so you can see what the AI got wrong, how long corrections take, and whether the model
            is improving.
          </p>
        </section>
      </article>
    </div>
  );
}
