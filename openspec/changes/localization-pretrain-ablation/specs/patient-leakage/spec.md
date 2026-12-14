## ADDED Requirements

### Requirement: Paired development-only patient leakage control

Group D SHALL reuse A's final classification schedule, model seed, augmentation
and optimizer. The nine primary A/B/C runs SHALL remain unchanged.

#### Scenario: Construct the paired development split
- **WHEN** original Figshare metadata passes patient-level preflight
- **THEN** sample floor(n/2) slices from each fold-4 patient with split seed 2026
- **AND** replace an equal number of same-label training positions without replacement
- **AND** exclude fold 5 and retain all remaining fold-4 slices for both evaluations
- **AND** reject resume if the ordered split fingerprint changes

#### Scenario: Compare a matched pair
- **WHEN** A and D have committed their final step M under the same configuration and seed
- **THEN** compare last.pt on identical development slices using accuracy and fixed three-class macro-F1
- **AND** report D minus A, patient overlap counts and split identity separately from formal test analysis
