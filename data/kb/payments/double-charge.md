---
id: double-charge
title: Charged twice for one purchase
intents: [double_charged]
effective_date: 2026-01-01
provenance: frontier_draft
---
If a single purchase is charged twice, usually because the payment was retried while the first attempt was still processing, only one payment is kept against the order. The duplicate payment is identified automatically and refunded to the source within the refund timeline for that payment method: 1 to 3 working days for UPI, 3 to 5 for net banking and 5 to 7 for cards. The customer can see both transactions and the refund status in the payment history of the order. If the duplicate is not refunded after 7 working days, support will escalate it with both transaction IDs.
