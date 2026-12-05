# Validation crop diagnostic

The crop experiment found both localization failures and wrong labels on correctly located objects. The strongest example was a carrier bag. Bottle-service assigned PET on the full image, on the automatic crop and on the manually reviewed crop, while material-service correctly identified plastic on all three inputs.

## Scope and method

The panel contains **24 reviewed objects across 12 validation images**. Eight images had complete reviewed annotations, including one background image. Four cluttered images contributed selected objects only and were excluded from image-level localization totals. The review manifest overrides five incompatible material labels for the selected cans, aluminum tray and plastic condiment cup. It leaves the original annotations intact. Subtype scores cover five visually identifiable positive examples. The partially visible blue bottle has an unknown resin subtype, and the panel has no verified HDPE positive or egg-carton annotation.

All inputs ran through the same local Faster R-CNN checkpoints, JPEG encoding and service postprocessing (minimum score 0.50, class-agnostic NMS IoU 0.50). Full images were evaluated per detector. The automatic input used a recycle proposal and its predicted neighbors. The oracle input used a manually reviewed annotation and the other reviewed boxes. Crops in the main comparison used 8% padding per side. The utility ran every detector independently for diagnosis and replayed the normal cascade on the matched automatic objects.

Localization uses one-to-one, class-agnostic matching at IoU ≥ 0.50. The classification comparison counts accepted boxes with IoU below 0.50 as off-target. A wrong class requires a box on the correct target. Missing proposals and missing accepted detections have their own outcomes. The report records each candidate’s rejection reason and coordinates, as well as the final cascade decision when available. Counts of rejections refer to candidate–target comparisons. The service has already filtered some candidates before the utility can see them.

| Checkpoint | Foreground IDs in order |
|---|---|
| recycle | 1 organique, 2 recyclable |
| material | 1 carton, 2 papier, 3 plastique, 4 metal, 5 verre |
| bottle | 1 canette_alu, 2 bouteille_pet, 3 bouteille_verre, 4 bouteille_lait_hdpe |

The checkpoints, service declarations and training configs agree, including the background slot at ID 0 in the detector head. The JSON report records the checkpoint hashes and class indices. Training-label accuracy requires independent checks.

## Localization and classification

On the eight complete images, the recycle detector localized **11 of 14 targets** with four unmatched proposals. Across the 12 images, automatic crops were available for **17 of 24** reviewed targets.

The following table uses those same 17 targets for all three input types. The denominators for material and container are the eligible objects with reviewed labels.

| Accepted, correctly localized and correctly labeled | Full image | Automatic crop | Oracle crop |
|---|---:|---:|---:|
| Organic or recyclable | 14/17 | 9/17 | 11/17 |
| Material | 5/10 | 7/10 | 7/10 |
| Container subtype | 2/5 | 2/5 | 3/5 |

Of the ten paired material examples, automatic crops yielded seven correct labels, one wrong class, one off-target box and one case with no accepted output. Oracle crops yielded seven correct labels and three wrong classes. For category on automatic crops, three of the eight errors came from an off-target box, two from a wrong class and three from no accepted output.

## High-score subtype errors

- **Plastic carrier bags.** The PET scores were 0.983 on the full scene, 0.986 on the automatic crop and 0.987 on the oracle crop. The cascade promoted the bag to PET because the material prediction was plastic. The manually reviewed water bottle scored 0.988 on the oracle crop.
- **Crushed cans.** The two manually reviewed metal cans received PET scores of 0.945 and 0.922 on oracle crops. On their automatic crops, the cascade rejected PET as incompatible with metal and retained the material label.
- **Apple core and eggshell.** The validation apple core routed to organic at 0.999. When queried independently, bottle-service labeled its oracle crop as glass bottle at 0.844. A reviewed eggshell followed recyclable → plastic → HDPE in the normal cascade and received HDPE at 0.905 on its oracle crop.
- **Glass wine bottle.** On the same oracle crop, material-service predicted plastic at 0.935 and bottle-service correctly predicted glass bottle at 0.994. The two stages can disagree even with a reviewed box.
- **Off-target PET.** A 0.991 PET detection on the automatic crop of a cardboard box passed the automatic box matcher and had IoU below 0.50 against the reviewed object. The normal cascade kept the cardboard classification.

At scores ≥ 0.90, PET was accepted on the reviewed target in 1 of 18 known non-bottles on full images, 1 of 12 on automatic crops and 1 of 18 on oracle crops. These input counts use the same selected panel. The JSON includes both raw hits anywhere in the supplied image and hits on the reviewed object, so a neighboring bottle does not count as an on-target error.

## Validation-only geometry alternatives

| Automatic crop margin per side | Crops containing ≥10% of a reviewed neighbor’s box | Crops covering <95% of the target box |
|---|---:|---:|
| 0% | 7/17 | 12/17 |
| 8% | 11/17 | 4/17 |
| 20% | 12/17 | 2/17 |

Material correctness remained 7/10 at all three margins. Even oracle crops with 8% padding included a reviewed neighbor in 14/24 cases. These measurements use rectangular boxes and visible reviewed targets.

The production duplicate check uses high IoU and close centers. Every recycle proposal in this panel passed the application’s duplicate check after the service’s NMS. A small cap can sit almost entirely inside a bottle while sharing little IoU. An experimental rule required at least 90% containment, a candidate at most half the parent’s area, and a separate bottle prediction supporting the parent. It removed a water-bottle cap and a partial bag box on the eight complete images. The 11 matched objects remained matched. The bag suppression itself relied on the same false PET evidence, so the rule stays diagnostic. The running cascade retains its existing geometry settings.
