eval_documents = [
    {
        "chunk_id": 1,
        "text": "Full-time employees receive 20 days of paid annual leave per calendar year."
    },
    {
        "chunk_id": 2,
        "text": "Employees may carry over up to 5 unused annual leave days into the next calendar year."
    },
    {
        "chunk_id": 3,
        "text": "Annual leave requests of more than five consecutive working days require manager approval."
    },
    {
        "chunk_id": 4,
        "text": "Employees receive 10 days of paid sick leave each year."
    },
    {
        "chunk_id": 5,
        "text": "Employees are entitled to public holidays according to the local office calendar."
    },
    {
        "chunk_id": 6,
        "text": "Unused sick leave cannot be converted into annual leave."
    },
    {
        "chunk_id": 7,
        "text": "Employees may request unpaid leave after exhausting their annual leave balance."
    },
    {
        "chunk_id": 8,
        "text": "New employees accrue annual leave from their first day of employment."
    },
    {
        "chunk_id": 9,
        "text": "Remote employees may work from home up to three days per week."
    },
    {
        "chunk_id": 10,
        "text": "Employees must obtain manager approval before changing their regular remote-work schedule."
    },
    {
        "chunk_id": 11,
        "text": "Employees working remotely must use company-approved devices and VPN access."
    },
    {
        "chunk_id": 12,
        "text": "Employees may temporarily work from another city for up to ten business days with manager approval."
    },
    {
        "chunk_id": 13,
        "text": "All employees are expected to work from their designated office at least two days per week."
    },
    {
        "chunk_id": 14,
        "text": "Company laptops must use full-disk encryption and approved endpoint protection software."
    },
    {
        "chunk_id": 15,
        "text": "Employees must follow the information security policy when accessing confidential company data."
    },
    {
        "chunk_id": 16,
        "text": "Passwords must contain at least twelve characters and must not be shared with other employees."
    },
    {
        "chunk_id": 17,
        "text": "Multi-factor authentication is required for access to internal company systems."
    },
    {
        "chunk_id": 18,
        "text": "Employees must report suspected phishing emails to the security team."
    },
    {
        "chunk_id": 19,
        "text": "The company provides health insurance coverage to eligible full-time employees."
    },
    {
        "chunk_id": 20,
        "text": "Dental and vision coverage may be added during the annual benefits enrollment period."
    },
    {
        "chunk_id": 21,
        "text": "Employees may enroll eligible dependents in the company health insurance plan."
    },
    {
        "chunk_id": 22,
        "text": "The employee assistance program provides confidential counseling and mental wellbeing support."
    },
    {
        "chunk_id": 23,
        "text": "Employees are expected to complete annual compliance training."
    },
    {
        "chunk_id": 24,
        "text": "Performance reviews are conducted twice per year."
    },
    {
        "chunk_id": 25,
        "text": "Employees should discuss career development goals with their manager during performance reviews."
    },
]

eval_cases = [
    {
        "query": "How much paid vacation do full-time employees get each year?",
        "relevant_chunk_ids": [1],
    },
    {
        "query": "Can unused vacation days be moved to next year?",
        "relevant_chunk_ids": [2],
    },
    {
        "query": "Do long vacation requests need approval?",
        "relevant_chunk_ids": [3],
    },
    {
        "query": "How many sick days are provided annually?",
        "relevant_chunk_ids": [4],
    },
    {
        "query": "Can employees take unpaid time off after using all vacation days?",
        "relevant_chunk_ids": [7],
    },
    {
        "query": "When do new hires start earning vacation time?",
        "relevant_chunk_ids": [8],
    },
    {
        "query": "How often can employees work from home?",
        "relevant_chunk_ids": [9],
    },
    {
        "query": "Can someone change their normal remote working days without approval?",
        "relevant_chunk_ids": [10],
    },
    {
        "query": "What security requirements apply when working remotely?",
        "relevant_chunk_ids": [11],
    },
    {
        "query": "How many days per week must employees come into the office?",
        "relevant_chunk_ids": [13],
    },
    {
        "query": "What must employees do when accessing confidential information?",
        "relevant_chunk_ids": [15],
    },
    {
        "query": "Is MFA mandatory for internal systems?",
        "relevant_chunk_ids": [17],
    },
    {
        "query": "Who is eligible for company medical insurance?",
        "relevant_chunk_ids": [19],
    },
    {
        "query": "Can employees add family members to their health insurance?",
        "relevant_chunk_ids": [21],
    },
    {
        "query": "How frequently are employee performance reviews held?",
        "relevant_chunk_ids": [24],
    },
]