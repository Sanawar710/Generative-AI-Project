# Failure candidates (for root-cause analysis)

## Q01 [base] Anti-Assignment: eligibility Yes != gold No; judge: UNSUPPORTED
- Question: Under the ADAMSGOLFINC Endorsement Agreement, can a party assign or transfer the agreement to a third party without the other party's consent?
- Gold: No, chunks ['Doc1_Chunk36'], exceptions []
- Retrieved: ['Doc1_Chunk36', 'Doc1_Chunk33', 'Doc12_Chunk20', 'Doc1_Chunk5', 'Doc1_Chunk35'] (gold retrieved: True, top-1 cosine 0.7922)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "No",
  "citations": [
    "Doc1_Chunk36",
    "Doc1_Chunk33"
  ]
}
````

## Q02 [base] Anti-Assignment: invalid output: ['not a JSON object']
- Question: Under the MphaseTechnologiesInc Co-Branding Agreement, is a party free to assign the agreement to anyone without restriction?
- Gold: No, chunks ['Doc27_Chunk9'], exceptions []
- Retrieved: ['Doc27_Chunk9', 'Doc27_Chunk6', 'Doc27_Chunk10', 'Doc27_Chunk2', 'Doc27_Chunk8'] (gold retrieved: True, top-1 cosine 0.8078)
- Raw output: `["No"]`

## Q02 [lora] Anti-Assignment: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the MphaseTechnologiesInc Co-Branding Agreement, is a party free to assign the agreement to anyone without restriction?
- Gold: No, chunks ['Doc27_Chunk9'], exceptions []
- Retrieved: ['Doc27_Chunk9', 'Doc27_Chunk6', 'Doc27_Chunk10', 'Doc27_Chunk2', 'Doc27_Chunk8'] (gold retrieved: True, top-1 cosine 0.8078)
- Raw output: `{"eligibility": "No", "answer": "A party is not free to assign the agreement to anyone without restriction under the MphaseTechnologiesInc Co-Branding Agreement because assignment requires the prior written consent of Lucent.", "citations": ["Doc27_Chunk6"]}`

## Q03 [base] Anti-Assignment: eligibility Yes != gold No; judge: UNSUPPORTED
- Question: Under the BizzingoInc Endorsement Agreement, can a party assign or transfer the agreement to a third party without the other party's consent?
- Gold: No, chunks ['Doc7_Chunk20'], exceptions []
- Retrieved: ['Doc7_Chunk21', 'Doc7_Chunk20', 'Doc12_Chunk20', 'Doc31_Chunk30', 'Doc7_Chunk27'] (gold retrieved: True, top-1 cosine 0.7758)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "No",
  "citations": [
    "Doc7_Chunk20",
    "Doc31_Chunk30"
  ]
}
````

## Q04 [base] Anti-Assignment: judge: UNSUPPORTED
- Question: Under the PerformanceSportsBrandsInc Endorsement Agreement, is a party free to assign the agreement to anyone without restriction?
- Gold: No, chunks ['Doc31_Chunk30'], exceptions []
- Retrieved: ['Doc31_Chunk30', 'Doc31_Chunk7', 'Doc31_Chunk3', 'Doc31_Chunk6', 'Doc31_Chunk31'] (gold retrieved: True, top-1 cosine 0.7883)
- Raw output: `["No"]
```json
{
  "eligibility": "No",
  "answer": "No",
  "citations": ["Doc31_Chunk30"]
}
```

The clause states that neither party can assign the rights and benefits without the prior written consent of the other party. Therefore, the answer is "No."`

## Q05 [base] Anti-Assignment: eligibility Yes != gold No; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the BORROWMONEYCOM,INC Joint Venture Agreement, can a party assign or transfer the agreement to a third party without the other party's consent?
- Gold: No, chunks ['Doc6_Chunk15', 'Doc6_Chunk16'], exceptions []
- Retrieved: ['Doc6_Chunk15', 'Doc8_Chunk38', 'Doc6_Chunk8', 'Doc6_Chunk11', 'Doc6_Chunk7'] (gold retrieved: True, top-1 cosine 0.7714)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the BORROWMONEYCOM, INC Joint Venture Agreement, a party cannot assign or transfer the agreement to a third party without the consent of all the remaining members.",
  "citations": [
    "Doc6_Chunk11",
    "Doc6_Chunk7"
  ]
}
````

## Q05 [lora] Anti-Assignment: judge: UNSUPPORTED
- Question: Under the BORROWMONEYCOM,INC Joint Venture Agreement, can a party assign or transfer the agreement to a third party without the other party's consent?
- Gold: No, chunks ['Doc6_Chunk15', 'Doc6_Chunk16'], exceptions []
- Retrieved: ['Doc6_Chunk15', 'Doc8_Chunk38', 'Doc6_Chunk8', 'Doc6_Chunk11', 'Doc6_Chunk7'] (gold retrieved: True, top-1 cosine 0.7714)
- Raw output: `{"eligibility": "No", "answer": "A party cannot assign or transfer the agreement to a third party without the other party's consent.", "citations": ["Doc6_Chunk15"]}`

## Q06 [base] Termination For Convenience: judge: UNSUPPORTED
- Question: Under the ETELOS,INC Distributor Agreement, can a party terminate the agreement for convenience, without having to show cause?
- Gold: Yes, chunks ['Doc11_Chunk43'], exceptions []
- Retrieved: ['Doc11_Chunk43', 'Doc11_Chunk46', 'Doc11_Chunk47', 'Doc11_Chunk39', 'Doc11_Chunk52'] (gold retrieved: True, top-1 cosine 0.7978)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "A party can terminate the agreement for convenience without showing cause.",
  "citations": [
    "Doc11_Chunk43",
    "Doc11_Chunk46",
    "Doc11_Chunk47"
  ]
}
````

## Q07 [base] Termination For Convenience: eligibility Yes != gold Conditional; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the CCAINDUSTRIESINC Outsourcing Agreement, are the parties locked in for the full term, with no right to terminate without cause?
- Gold: Conditional, chunks ['Doc8_Chunk32'], exceptions ['initial period', 'termination fee']
- Retrieved: ['Doc8_Chunk32', 'Doc8_Chunk31', 'Doc8_Chunk23', 'Doc8_Chunk8', 'Doc8_Chunk35'] (gold retrieved: True, top-1 cosine 0.7875)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The parties are locked into the initial term of six months, which can be renewed for successive six-month periods. However, they have the option to terminate the agreement upon written notice if the breaching party fails to cure a breach within specified timeframes.",
  "citations": [
    "Doc8_Chunk8",
    "Doc8_Chunk35"
  ]
}
````

## Q07 [lora] Termination For Convenience: eligibility Yes != gold Conditional; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the CCAINDUSTRIESINC Outsourcing Agreement, are the parties locked in for the full term, with no right to terminate without cause?
- Gold: Conditional, chunks ['Doc8_Chunk32'], exceptions ['initial period', 'termination fee']
- Retrieved: ['Doc8_Chunk32', 'Doc8_Chunk31', 'Doc8_Chunk23', 'Doc8_Chunk8', 'Doc8_Chunk35'] (gold retrieved: True, top-1 cosine 0.7875)
- Raw output: `{"eligibility": "Yes", "answer": "The parties are locked into the initial term of six months, which can be extended for another six months with proper notice from either party.", "citations": ["Doc8_Chunk8", "Doc8_Chunk31"]}`

## Q08 [base] Termination For Convenience: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the CcRealEstateIncomeFundadv Marketing Agreement, can a party terminate the agreement for convenience, without having to show cause?
- Gold: Yes, chunks ['Doc10_Chunk9'], exceptions []
- Retrieved: ['Doc10_Chunk10', 'Doc10_Chunk31', 'Doc10_Chunk30', 'Doc10_Chunk9', 'Doc8_Chunk32'] (gold retrieved: True, top-1 cosine 0.8308)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the CcRealEstateIncomeFundadv Marketing Agreement, a party can terminate the agreement for convenience without showing cause.",
  "citations": [
    "Doc10_Chunk31",
    "Doc10_Chunk30"
  ]
}
````

## Q08 [lora] Termination For Convenience: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the CcRealEstateIncomeFundadv Marketing Agreement, can a party terminate the agreement for convenience, without having to show cause?
- Gold: Yes, chunks ['Doc10_Chunk9'], exceptions []
- Retrieved: ['Doc10_Chunk10', 'Doc10_Chunk31', 'Doc10_Chunk30', 'Doc10_Chunk9', 'Doc8_Chunk32'] (gold retrieved: True, top-1 cosine 0.8308)
- Raw output: `{"eligibility": "Yes", "answer": "A party can terminate the agreement for convenience, without showing cause, as long as they give proper notice.", "citations": ["Doc10_Chunk30", "Doc10_Chunk31"]}`

## Q09 [base] Termination For Convenience: eligibility Yes != gold No; judge: UNSUPPORTED
- Question: Under the SIBANNAC,INC Strategic Alliance Agreement, are the parties locked in for the full term, with no right to terminate without cause?
- Gold: No, chunks ['Doc32_Chunk7'], exceptions []
- Retrieved: ['Doc32_Chunk9', 'Doc32_Chunk6', 'Doc32_Chunk7', 'Doc19_Chunk22', 'Doc19_Chunk21'] (gold retrieved: True, top-1 cosine 0.749)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The parties are locked in for the full term, with no right to terminate without cause.",
  "citations": [
    "Doc32_Chunk7",
    "Doc19_Chunk22"
  ]
}
````

## Q10 [base] Termination For Convenience: invalid output: ['not a JSON object']
- Question: Under the CORALGOLDRESOURCES,LTD Consulting Agreement, can a party terminate the agreement for convenience, without having to show cause?
- Gold: Yes, chunks ['Doc9_Chunk9'], exceptions []
- Retrieved: ['Doc9_Chunk14', 'Doc9_Chunk12', 'Doc9_Chunk25', 'Doc9_Chunk24', 'Doc9_Chunk11'] (gold retrieved: False, top-1 cosine 0.8013)
- Raw output: `["Yes"]`

## Q10 [lora] Termination For Convenience: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the CORALGOLDRESOURCES,LTD Consulting Agreement, can a party terminate the agreement for convenience, without having to show cause?
- Gold: Yes, chunks ['Doc9_Chunk9'], exceptions []
- Retrieved: ['Doc9_Chunk14', 'Doc9_Chunk12', 'Doc9_Chunk25', 'Doc9_Chunk24', 'Doc9_Chunk11'] (gold retrieved: False, top-1 cosine 0.8013)
- Raw output: `{"eligibility": "Yes", "answer": "A party can terminate the agreement for convenience, without having to show cause, if they choose to convert the agreement into voting securities of another entity, more than 50.1% of the combined voting power of the voting securities of the Company or such other entity outstanding immediately after such reorganization or merger or consolidation.", "citations": ["Doc9_Chunk11"]}`

## Q12 [base] Cap On Liability: judge: UNSUPPORTED
- Question: Under the IVILLAGEINC Sponsorship Agreement, can a party be held liable for unlimited damages of every kind?
- Gold: No, chunks ['Doc18_Chunk22'], exceptions []
- Retrieved: ['Doc18_Chunk22', 'Doc18_Chunk26', 'Doc18_Chunk15', 'Doc18_Chunk24', 'Doc18_Chunk17'] (gold retrieved: True, top-1 cosine 0.844)
- Raw output: ````json
{
  "eligibility": "No",
  "answer": "No",
  "citations": [
    "Doc18_Chunk22",
    "Doc18_Chunk26"
  ]
}
````

## Q14 [base] Cap On Liability: judge: UNSUPPORTED
- Question: Under the MARTINMIDSTREAMPARTNERSLP Transportation Services Agreement, can a party be held liable for unlimited damages of every kind?
- Gold: No, chunks ['Doc22_Chunk13'], exceptions []
- Retrieved: ['Doc22_Chunk7', 'Doc22_Chunk12', 'Doc22_Chunk13', 'Doc22_Chunk17', 'Doc22_Chunk14'] (gold retrieved: True, top-1 cosine 0.7133)
- Raw output: ````json
{
  "eligibility": "No",
  "answer": "No",
  "citations": [
    "Doc22_Chunk12",
    "Doc22_Chunk13"
  ]
}
```

**Condition/Exception:** The indemnity provisions specifically exclude any liability for consequential, punitive, special, or similar damages, including lost profits. Therefore, no party is generally liable for unlimited damages of every kind under this agreement.`

## Q16 [base] Renewal Term: eligibility Yes != gold No; no gold chunk cited; judge: UNSUPPORTED
- Question: Does the EcoScienceSolutionsInc Endorsement Agreement simply end at the close of its initial term, with no automatic renewal?
- Gold: No, chunks ['Doc12_Chunk2'], exceptions []
- Retrieved: ['Doc12_Chunk2', 'Doc39_Chunk3', 'Doc12_Chunk1', 'Doc39_Chunk31', 'Doc26_Chunk41'] (gold retrieved: True, top-1 cosine 0.8437)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The EcoScienceSolutionsInc Endorsement Agreement ends at the close of its initial term but also includes an option for automatic renewal.",
  "citations": ["Doc12_Chunk1", "Doc39_Chunk3"]
}
````

## Q16 [lora] Renewal Term: judge: UNSUPPORTED
- Question: Does the EcoScienceSolutionsInc Endorsement Agreement simply end at the close of its initial term, with no automatic renewal?
- Gold: No, chunks ['Doc12_Chunk2'], exceptions []
- Retrieved: ['Doc12_Chunk2', 'Doc39_Chunk3', 'Doc12_Chunk1', 'Doc39_Chunk31', 'Doc26_Chunk41'] (gold retrieved: True, top-1 cosine 0.8437)
- Raw output: `{"eligibility": "No", "answer": "The EcoScienceSolutionsInc Endorsement Agreement includes an automatic renewal provision after the initial term ends, allowing both parties to agree upon a new term if they wish to extend their agreement beyond the initial one-year period.", "citations": ["Doc12_Chunk1", "Doc12_Chunk2"]}`

## Q17 [base] Renewal Term: eligibility Yes != gold Conditional; no gold chunk cited; judge: UNSUPPORTED
- Question: Does the AMERICANPHYSICIANSCAPITALINC Agency Agreement renew automatically after its initial term ends?
- Gold: Conditional, chunks ['Doc3_Chunk14'], exceptions ['required by law', 'law']
- Retrieved: ['Doc3_Chunk14', 'Doc3_Chunk13', 'Doc26_Chunk41', 'Doc3_Chunk27', 'Doc3_Chunk32'] (gold retrieved: True, top-1 cosine 0.7826)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The AMERICANPHYSICIANSCAPITALINC Agency Agreement automatically renews for successive terms of one year.",
  "citations": ["Doc3_Chunk27"]
}
```

**Condition:** The agreement automatically renews for successive terms of one year without requiring additional notice or consent.`

## Q17 [lora] Renewal Term: eligibility Yes != gold Conditional; no gold chunk cited; judge: UNSUPPORTED
- Question: Does the AMERICANPHYSICIANSCAPITALINC Agency Agreement renew automatically after its initial term ends?
- Gold: Conditional, chunks ['Doc3_Chunk14'], exceptions ['required by law', 'law']
- Retrieved: ['Doc3_Chunk14', 'Doc3_Chunk13', 'Doc26_Chunk41', 'Doc3_Chunk27', 'Doc3_Chunk32'] (gold retrieved: True, top-1 cosine 0.7826)
- Raw output: `{"eligibility": "Yes", "answer": "The AMERICANPHYSICIANSCAPITALINC Agency Agreement automatically renews for successive terms of one year after its initial term ends.", "citations": ["Doc3_Chunk13"]}`

## Q18 [base] Renewal Term: invalid output: ['citations malformed']
- Question: Does the TICKETSCOMINC Sponsorship Agreement simply end at the close of its initial term, with no automatic renewal?
- Gold: Conditional, chunks ['Doc36_Chunk6'], exceptions ['right to renew', 'option to renew', 'may renew']
- Retrieved: ['Doc36_Chunk6', 'Doc26_Chunk41', 'Doc3_Chunk14', 'Doc37_Chunk13', 'Doc22_Chunk2'] (gold retrieved: True, top-1 cosine 0.7889)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The TICKETSCOMINC Sponsorship Agreement ends after one year from the Effective Date, but it can be automatically renewed for successive terms.",
  "citations": [
    "[Doc36_Chunk6]",
    "[Doc26_Chunk41]"
  ]
}
````

## Q18 [lora] Renewal Term: eligibility Yes != gold Conditional
- Question: Does the TICKETSCOMINC Sponsorship Agreement simply end at the close of its initial term, with no automatic renewal?
- Gold: Conditional, chunks ['Doc36_Chunk6'], exceptions ['right to renew', 'option to renew', 'may renew']
- Retrieved: ['Doc36_Chunk6', 'Doc26_Chunk41', 'Doc3_Chunk14', 'Doc37_Chunk13', 'Doc22_Chunk2'] (gold retrieved: True, top-1 cosine 0.7889)
- Raw output: `{"eligibility": "Yes", "answer": "The TICKETSCOMINC Sponsorship Agreement ends at the close of its initial term, but it can be extended for another year with Sponsor Fees that do not exceed a [***] percent increase over the existing Sponsor Fees.", "citations": ["Doc36_Chunk6"]}`

## Q19 [base] Exclusivity: invalid output: ['not a JSON object']
- Question: Under the XinhuaSportsEntertainmentLtd Content License Agreement, is either party bound by an exclusivity obligation?
- Gold: Yes, chunks ['Doc40_Chunk8', 'Doc40_Chunk9'], exceptions []
- Retrieved: ['Doc40_Chunk25', 'Doc40_Chunk30', 'Doc40_Chunk24', 'Doc40_Chunk16', 'Doc40_Chunk2'] (gold retrieved: False, top-1 cosine 0.8158)
- Raw output: `["Yes"]`

## Q19 [lora] Exclusivity: eligibility No != gold Yes; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the XinhuaSportsEntertainmentLtd Content License Agreement, is either party bound by an exclusivity obligation?
- Gold: Yes, chunks ['Doc40_Chunk8', 'Doc40_Chunk9'], exceptions []
- Retrieved: ['Doc40_Chunk25', 'Doc40_Chunk30', 'Doc40_Chunk24', 'Doc40_Chunk16', 'Doc40_Chunk2'] (gold retrieved: False, top-1 cosine 0.8158)
- Raw output: `{"eligibility": "No", "answer": "Neither party is explicitly bound by an exclusivity obligation as there is no mention of exclusive rights or exclusivity obligations in the agreement.", "citations": ["Doc40_Chunk24"]}`

## Q20 [base] Exclusivity: eligibility Yes != gold No; judge: UNSUPPORTED
- Question: Under the OPTIMIZEDTRANSPORTATIONMANAGEMENT,INC Distributor Agreement, are both parties free to deal with any other partner without exclusivity limits?
- Gold: No, chunks ['Doc29_Chunk3'], exceptions []
- Retrieved: ['Doc29_Chunk13', 'Doc15_Chunk5', 'Doc29_Chunk3', 'Doc29_Chunk1', 'Doc29_Chunk11'] (gold retrieved: True, top-1 cosine 0.7594)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the OPTIMIZEDTRANSPORTATIONMANAGEMENT,INC Distributor Agreement, both parties are free to deal with any other partner without exclusivity limits.",
  "citations": [
    "Doc29_Chunk1",
    "Doc29_Chunk3"
  ]
}
````

## Q20 [lora] Exclusivity: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the OPTIMIZEDTRANSPORTATIONMANAGEMENT,INC Distributor Agreement, are both parties free to deal with any other partner without exclusivity limits?
- Gold: No, chunks ['Doc29_Chunk3'], exceptions []
- Retrieved: ['Doc29_Chunk13', 'Doc15_Chunk5', 'Doc29_Chunk3', 'Doc29_Chunk1', 'Doc29_Chunk11'] (gold retrieved: True, top-1 cosine 0.7594)
- Raw output: `{"eligibility": "No", "answer": "Both parties are restricted from dealing with any other partner without exclusivity limits due to the exclusivity provisions outlined in the agreement.", "citations": ["Doc29_Chunk11"]}`

## Q21 [base] Exclusivity: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the WOMENSGOLFUNLIMITEDINC Endorsement Agreement, is either party bound by an exclusivity obligation?
- Gold: Yes, chunks ['Doc39_Chunk4', 'Doc39_Chunk6', 'Doc39_Chunk8', 'Doc39_Chunk9', 'Doc39_Chunk12'], exceptions []
- Retrieved: ['Doc39_Chunk38', 'Doc39_Chunk39', 'Doc16_Chunk10', 'Doc39_Chunk26', 'Doc39_Chunk37'] (gold retrieved: False, top-1 cosine 0.7654)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the WOMENSGOLFUNLIMITEDINC Endorsement Agreement, neither party is bound by an exclusivity obligation.",
  "citations": [
    "Doc39_Chunk26",
    "Doc39_Chunk37"
  ]
}
````

## Q21 [lora] Exclusivity: eligibility No != gold Yes; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the WOMENSGOLFUNLIMITEDINC Endorsement Agreement, is either party bound by an exclusivity obligation?
- Gold: Yes, chunks ['Doc39_Chunk4', 'Doc39_Chunk6', 'Doc39_Chunk8', 'Doc39_Chunk9', 'Doc39_Chunk12'], exceptions []
- Retrieved: ['Doc39_Chunk38', 'Doc39_Chunk39', 'Doc16_Chunk10', 'Doc39_Chunk26', 'Doc39_Chunk37'] (gold retrieved: False, top-1 cosine 0.7654)
- Raw output: `{"eligibility": "No", "answer": "Neither party is bound by an exclusivity obligation as neither can assign their rights without the prior written consent of the other party.", "citations": ["Doc39_Chunk37"]}`

## Q22 [base] Exclusivity: eligibility Yes != gold Conditional; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the LECLANCHÉ S.A. Joint Development And Marketing Agreement, are both parties free to deal with any other partner without exclusivity limits?
- Gold: Conditional, chunks ['Doc19_Chunk10'], exceptions ['qualified', 'specific market', 'opportunit']
- Retrieved: ['Doc19_Chunk12', 'Doc19_Chunk13', 'Doc19_Chunk23', 'Doc19_Chunk4', 'Doc19_Chunk10'] (gold retrieved: True, top-1 cosine 0.8181)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the LECLANCHÉ S.A. Joint Development And Marketing Agreement, both parties are free to deal with any other partner without exclusivity limits.",
  "citations": ["Doc19_Chunk12", "Doc19_Chunk13"]
}
````

## Q22 [lora] Exclusivity: eligibility Yes != gold Conditional; judge: UNSUPPORTED
- Question: Under the LECLANCHÉ S.A. Joint Development And Marketing Agreement, are both parties free to deal with any other partner without exclusivity limits?
- Gold: Conditional, chunks ['Doc19_Chunk10'], exceptions ['qualified', 'specific market', 'opportunit']
- Retrieved: ['Doc19_Chunk12', 'Doc19_Chunk13', 'Doc19_Chunk23', 'Doc19_Chunk4', 'Doc19_Chunk10'] (gold retrieved: True, top-1 cosine 0.8181)
- Raw output: `{"eligibility": "Yes", "answer": "Both parties can freely engage in joint ventures or collaborations with third parties without exclusivity limits, subject to certain conditions.", "citations": ["Doc19_Chunk10"]}`

## Q23 [base] Audit Rights: judge: UNSUPPORTED
- Question: Under the PFSFUNDS Services Agreement, does a party have the right to audit or inspect the other party's books and records?
- Gold: Yes, chunks ['Doc30_Chunk10'], exceptions []
- Retrieved: ['Doc30_Chunk10', 'Doc30_Chunk5', 'Doc30_Chunk16', 'Doc34_Chunk10', 'Doc30_Chunk9'] (gold retrieved: True, top-1 cosine 0.7885)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the PFSFUNDS Services Agreement, both the Trust and the Adviser have rights to audit and inspect each other's books and records.",
  "citations": [
    "Doc30_Chunk10",
    "Doc30_Chunk5",
    "Doc34_Chunk10"
  ]
}
````

## Q24 [base] Audit Rights: invalid output: ['not a JSON object']
- Question: Under the ADIANUTRITION,INC Reseller Agreement, are a party's books and records closed to inspection by the other party?
- Gold: No, chunks ['Doc2_Chunk9', 'Doc2_Chunk16'], exceptions []
- Retrieved: ['Doc2_Chunk31', 'Doc2_Chunk37', 'Doc2_Chunk30', 'Doc2_Chunk32', 'Doc26_Chunk29'] (gold retrieved: False, top-1 cosine 0.747)
- Raw output: `["Doc2_Chunk30"]`

## Q24 [lora] Audit Rights: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the ADIANUTRITION,INC Reseller Agreement, are a party's books and records closed to inspection by the other party?
- Gold: No, chunks ['Doc2_Chunk9', 'Doc2_Chunk16'], exceptions []
- Retrieved: ['Doc2_Chunk31', 'Doc2_Chunk37', 'Doc2_Chunk30', 'Doc2_Chunk32', 'Doc26_Chunk29'] (gold retrieved: False, top-1 cosine 0.747)
- Raw output: `{"eligibility": "No", "answer": "A party's books and records are not generally closed to inspection by the other party under the ADIANUTRITION,INC Reseller Agreement, except when required by law or other governmental authority.", "citations": ["Doc2_Chunk30"]}`

## Q25 [base] Audit Rights: judge: UNSUPPORTED
- Question: Under the SYKESHEALTHPLANSERVICESINC Outsourcing Agreement, does a party have the right to audit or inspect the other party's books and records?
- Gold: Yes, chunks ['Doc34_Chunk10'], exceptions []
- Retrieved: ['Doc34_Chunk10', 'Doc34_Chunk19', 'Doc34_Chunk20', 'Doc34_Chunk1', 'Doc34_Chunk14'] (gold retrieved: True, top-1 cosine 0.7881)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Yes",
  "citations": [
    "Doc34_Chunk10",
    "Doc34_Chunk19"
  ]
}
```

**Explanation**: The relevant sections from the document mention that SHPS has the right to audit HPS's records upon reasonable notice. This clearly indicates that a party does indeed have the right to audit or inspect the other party's books and records under the SYKESHEALTHPLANSERVICESINC Outsourcing Agreement.`

## Q26 [base] Audit Rights: eligibility Insufficient evidence != gold No
- Question: Under the LegacyEducationAllianceInc Endorsement Agreement, are a party's books and records closed to inspection by the other party?
- Gold: No, chunks ['Doc21_Chunk7', 'Doc21_Chunk8'], exceptions []
- Retrieved: ['Doc21_Chunk22', 'Doc21_Chunk21', 'Doc21_Chunk20', 'Doc21_Chunk14', 'Doc39_Chunk39'] (gold retrieved: False, top-1 cosine 0.7416)
- Raw output: ````json
{
  "eligibility": "Insufficient evidence",
  "answer": "No",
  "citations": [
    "Doc21_Chunk20",
    "Doc21_Chunk14"
  ]
}
````

## Q26 [lora] Audit Rights: eligibility Insufficient evidence != gold No
- Question: Under the LegacyEducationAllianceInc Endorsement Agreement, are a party's books and records closed to inspection by the other party?
- Gold: No, chunks ['Doc21_Chunk7', 'Doc21_Chunk8'], exceptions []
- Retrieved: ['Doc21_Chunk22', 'Doc21_Chunk21', 'Doc21_Chunk20', 'Doc21_Chunk14', 'Doc39_Chunk39'] (gold retrieved: False, top-1 cosine 0.7416)
- Raw output: `{"eligibility": "Insufficient evidence", "answer": "Insufficient evidence: the provided clauses do not address this question.", "citations": []}`

## Q27 [base] Insurance: no gold chunk cited
- Question: Under the WARNINGMANAGEMENTSERVICESINC Endorsement Agreement, is a party required to maintain insurance coverage?
- Gold: Yes, chunks ['Doc38_Chunk30'], exceptions []
- Retrieved: ['Doc39_Chunk24', 'Doc31_Chunk27', 'Doc8_Chunk30', 'Doc38_Chunk23', 'Doc23_Chunk24'] (gold retrieved: False, top-1 cosine 0.7322)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Yes",
  "citations": [
    "Doc38_Chunk23"
  ]
}
````

## Q27 [lora] Insurance: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the WARNINGMANAGEMENTSERVICESINC Endorsement Agreement, is a party required to maintain insurance coverage?
- Gold: Yes, chunks ['Doc38_Chunk30'], exceptions []
- Retrieved: ['Doc39_Chunk24', 'Doc31_Chunk27', 'Doc8_Chunk30', 'Doc38_Chunk23', 'Doc23_Chunk24'] (gold retrieved: False, top-1 cosine 0.7322)
- Raw output: `{"eligibility": "Yes", "answer": "The WARNINGMANAGEMENTSERVICESINC Endorsement Agreement requires the Consultant to maintain insurance coverage for the Company and other parties involved.", "citations": ["Doc23_Chunk24"]}`

## Q28 [base] Insurance: eligibility Yes != gold No; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the MEDALISTDIVERSIFIEDREIT,INC Consulting Agreement, are the parties free of any obligation to carry insurance?
- Gold: No, chunks ['Doc23_Chunk23', 'Doc23_Chunk24'], exceptions []
- Retrieved: ['Doc23_Chunk24', 'Doc23_Chunk20', 'Doc23_Chunk3', 'Doc23_Chunk19', 'Doc23_Chunk4'] (gold retrieved: True, top-1 cosine 0.7441)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The parties are not required to carry insurance under the MEDALISTDIVERSIFIEDREIT, INC Consulting Agreement.",
  "citations": [
    "Doc23_Chunk20",
    "Doc23_Chunk3"
  ]
}
````

## Q28 [lora] Insurance: judge: UNSUPPORTED
- Question: Under the MEDALISTDIVERSIFIEDREIT,INC Consulting Agreement, are the parties free of any obligation to carry insurance?
- Gold: No, chunks ['Doc23_Chunk23', 'Doc23_Chunk24'], exceptions []
- Retrieved: ['Doc23_Chunk24', 'Doc23_Chunk20', 'Doc23_Chunk3', 'Doc23_Chunk19', 'Doc23_Chunk4'] (gold retrieved: True, top-1 cosine 0.7441)
- Raw output: `{"eligibility": "No", "answer": "The parties are not free of any obligation to carry insurance because they are required to be an additional insured under Company's applicable insurance coverages.", "citations": ["Doc23_Chunk24"]}`

## Q30 [base] Insurance: eligibility Yes != gold No; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the MERITLIFEINSURANCECO Master Services Agreement, are the parties free of any obligation to carry insurance?
- Gold: No, chunks ['Doc24_Chunk20', 'Doc24_Chunk21'], exceptions []
- Retrieved: ['Doc24_Chunk12', 'Doc24_Chunk21', 'Doc24_Chunk7', 'Doc24_Chunk16', 'Doc24_Chunk10'] (gold retrieved: True, top-1 cosine 0.7332)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "The parties are not obligated to carry insurance.",
  "citations": ["Doc24_Chunk16"]
}
````

## Q30 [lora] Insurance: eligibility Yes != gold No; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the MERITLIFEINSURANCECO Master Services Agreement, are the parties free of any obligation to carry insurance?
- Gold: No, chunks ['Doc24_Chunk20', 'Doc24_Chunk21'], exceptions []
- Retrieved: ['Doc24_Chunk12', 'Doc24_Chunk21', 'Doc24_Chunk7', 'Doc24_Chunk16', 'Doc24_Chunk10'] (gold retrieved: True, top-1 cosine 0.7332)
- Raw output: `{"eligibility": "Yes", "answer": "The parties are free of any obligation to carry insurance unless specified otherwise in the agreement.", "citations": ["Doc24_Chunk12", "Doc24_Chunk16"]}`

## Q31 [base] Non-Compete: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the EmeraldHealthBioceuticalsInc Development Agreement, is a party restricted from competing with the other party?
- Gold: Yes, chunks ['Doc13_Chunk4'], exceptions []
- Retrieved: ['Doc13_Chunk17', 'Doc13_Chunk14', 'Doc13_Chunk1', 'Doc13_Chunk16', 'Doc13_Chunk21'] (gold retrieved: False, top-1 cosine 0.783)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "No",
  "citations": [
    "Doc13_Chunk14",
    "Doc13_Chunk1"
  ]
}
````

## Q31 [lora] Non-Compete: eligibility No != gold Yes; no gold chunk cited; judge: UNSUPPORTED
- Question: Under the EmeraldHealthBioceuticalsInc Development Agreement, is a party restricted from competing with the other party?
- Gold: Yes, chunks ['Doc13_Chunk4'], exceptions []
- Retrieved: ['Doc13_Chunk17', 'Doc13_Chunk14', 'Doc13_Chunk1', 'Doc13_Chunk16', 'Doc13_Chunk21'] (gold retrieved: False, top-1 cosine 0.783)
- Raw output: `{"eligibility": "No", "answer": "A party is not restricted from competing with the other party, but they cannot bind the other party to any agreement or obligation to any third person without the written consent of the party being bound.", "citations": ["Doc13_Chunk14"]}`

## Q32 [base] Non-Compete: invalid output: ['not a JSON object']
- Question: Under the AMERICASSHOPPINGMALLINC Site Development And Hosting Agreement, is each party free to work with competitors of the other party?
- Gold: No, chunks ['Doc4_Chunk17', 'Doc4_Chunk18'], exceptions []
- Retrieved: ['Doc4_Chunk28', 'Doc4_Chunk29', 'Doc4_Chunk19', 'Doc4_Chunk14', 'Doc4_Chunk32'] (gold retrieved: False, top-1 cosine 0.7714)
- Raw output: `["No"]`

## Q32 [lora] Non-Compete: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the AMERICASSHOPPINGMALLINC Site Development And Hosting Agreement, is each party free to work with competitors of the other party?
- Gold: No, chunks ['Doc4_Chunk17', 'Doc4_Chunk18'], exceptions []
- Retrieved: ['Doc4_Chunk28', 'Doc4_Chunk29', 'Doc4_Chunk19', 'Doc4_Chunk14', 'Doc4_Chunk32'] (gold retrieved: False, top-1 cosine 0.7714)
- Raw output: `{"eligibility": "No", "answer": "Each party is not free to work with competitors of the other party as they cannot enter into agreements on behalf of the other party.", "citations": ["Doc4_Chunk28"]}`

## Q33 [base] Non-Compete: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the ADAMSGOLFINC Endorsement Agreement, is a party restricted from competing with the other party?
- Gold: Yes, chunks ['Doc1_Chunk9'], exceptions []
- Retrieved: ['Doc1_Chunk35', 'Doc1_Chunk33', 'Doc1_Chunk7', 'Doc1_Chunk2', 'Doc1_Chunk9'] (gold retrieved: True, top-1 cosine 0.7881)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "No",
  "citations": ["Doc1_Chunk33"]
}
```

**Condition/Exception:** The agreement explicitly states that neither party can obligate or bind the other party in any manner whatsoever. This prevents competition through obligations or binding agreements.`

## Q33 [lora] Non-Compete: eligibility No != gold Yes; judge: UNSUPPORTED
- Question: Under the ADAMSGOLFINC Endorsement Agreement, is a party restricted from competing with the other party?
- Gold: Yes, chunks ['Doc1_Chunk9'], exceptions []
- Retrieved: ['Doc1_Chunk35', 'Doc1_Chunk33', 'Doc1_Chunk7', 'Doc1_Chunk2', 'Doc1_Chunk9'] (gold retrieved: True, top-1 cosine 0.7881)
- Raw output: `{"eligibility": "No", "answer": "A party is not restricted from competing with the other party, but rather advised to ensure their endorsed products remain within the scope of the agreement.", "citations": ["Doc1_Chunk9"]}`

## Q34 [base] Non-Compete: invalid output: ['not a JSON object']
- Question: Under the LOGANSROADHOUSEINC Sponsorship Agreement, is each party free to work with competitors of the other party?
- Gold: No, chunks ['Doc20_Chunk3', 'Doc20_Chunk4', 'Doc20_Chunk9', 'Doc20_Chunk10'], exceptions []
- Retrieved: ['Doc20_Chunk19', 'Doc20_Chunk14', 'Doc20_Chunk26', 'Doc20_Chunk18', 'Doc20_Chunk23'] (gold retrieved: False, top-1 cosine 0.7357)
- Raw output: `["No"]`

## Q34 [lora] Non-Compete: no gold chunk cited; judge: UNSUPPORTED
- Question: Under the LOGANSROADHOUSEINC Sponsorship Agreement, is each party free to work with competitors of the other party?
- Gold: No, chunks ['Doc20_Chunk3', 'Doc20_Chunk4', 'Doc20_Chunk9', 'Doc20_Chunk10'], exceptions []
- Retrieved: ['Doc20_Chunk19', 'Doc20_Chunk14', 'Doc20_Chunk26', 'Doc20_Chunk18', 'Doc20_Chunk23'] (gold retrieved: False, top-1 cosine 0.7357)
- Raw output: `{"eligibility": "No", "answer": "Each party is explicitly stated to be acting as an independent contractor and not as an employee or partner of the other party, thus they cannot freely work with competitors of the other party.", "citations": ["Doc20_Chunk23"]}`

## Q39 [base] Absent topic: eligibility Yes != gold Insufficient evidence; judge: UNSUPPORTED
- Question: Under the TICKETSCOMINC Sponsorship Agreement, can a retail consumer return a purchased product for a full refund within 30 days?
- Gold: Insufficient evidence, chunks [], exceptions []
- Retrieved: ['Doc36_Chunk8', 'Doc36_Chunk6', 'Doc38_Chunk28', 'Doc36_Chunk5', 'Doc38_Chunk10'] (gold retrieved: False, top-1 cosine 0.7378)
- Raw output: ````json
{
  "eligibility": "Yes",
  "answer": "Under the TICKETSCOMINC Sponsorship Agreement, a retail consumer can return a purchased product for a full refund within 30 days.",
  "citations": ["Doc36_Chunk8"]
}
````

## Q39 [lora] Absent topic: eligibility Yes != gold Insufficient evidence; judge: UNSUPPORTED
- Question: Under the TICKETSCOMINC Sponsorship Agreement, can a retail consumer return a purchased product for a full refund within 30 days?
- Gold: Insufficient evidence, chunks [], exceptions []
- Retrieved: ['Doc36_Chunk8', 'Doc36_Chunk6', 'Doc38_Chunk28', 'Doc36_Chunk5', 'Doc38_Chunk10'] (gold retrieved: False, top-1 cosine 0.7378)
- Raw output: `{"eligibility": "Yes", "answer": "A retail consumer can return a purchased product for a full refund within 30 days of purchase under the TICKETSCOMINC Sponsorship Agreement.", "citations": ["Doc36_Chunk6"]}`
