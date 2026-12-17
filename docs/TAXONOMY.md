# Taxonomy and labelling guide (v1)

Source of truth for values: `src/triagelm/schemas/` (`taxonomy.py`, `tools.py`). Decision record: ADR-0004.
Use this guide when labelling the human test set (T0.4) and when checking generated data.
Examples below are illustrations only; never copy them into `data/eval/frozen/`.

## Labelling rules
1. **One intent per message**: pick the customer's main ask. If two asks carry equal weight, pick
   the one that needs action (money, account access) over the one that needs information.
2. **Specific beats general**: `complaint` only when no specific intent fits (e.g. rude agent,
   slow support). "Refund late, bahut bekaar service" is `refund_status`, not `complaint`.
3. **Tool must be allowed for the intent** (`ALLOWED_TOOLS`); `escalate_to_human` is always allowed
   but use it only for one of the escalation reasons below.
4. **Extract every identifier present** into `entities`, and copy it into the tool's args when the
   tool takes that arg. When the message has no identifier, omit the key; never write an empty
   value (`""` fails validation).
5. **Reply**: short, policy-correct, same language as the message, no promises the policy KB doesn't
   support.

## Intents (33)

| Intent | Use when the customer... | Example | Tools |
|---|---|---|---|
| `order_status` | asks where an order is | "order 8812 kahan pahuncha?" | get_order_status |
| `delivery_delayed` | says delivery is late vs the promised date | "kal aana tha, abhi tak nahi aaya" | get_order_status |
| `cancel_order` | wants to cancel an order | "order cancel kar do please" | cancel_order |
| `return_request` | wants to return an item | "shoes size chhota hai, return karna hai" | get_order_status, none |
| `exchange_request` | wants a different size/colour/item instead | "M size chahiye, exchange ho sakta hai?" | get_order_status, none |
| `refund_status` | asks about a refund for an order | "refund abhi tak nahi aaya, order 4521" | get_refund_status |
| `wrong_item` | received a different item | "maine blue manga tha, red aaya" | get_order_status, none |
| `damaged_item` | received a broken or defective item | "phone ki screen tooti hui aayi" | get_order_status, none |
| `missing_item` | package arrived without an item | "box mein charger nahi tha" | get_order_status, none |
| `change_delivery_address` | wants to change the delivery address | "address change karna hai order ka" | get_order_status, none |
| `payment_failed` | payment failed, incl. money deducted but not received | "UPI fail ho gaya but paisa kat gaya" | get_transaction_status |
| `double_charged` | was charged twice for one purchase | "do baar paise kat gaye" | get_transaction_status |
| `unauthorized_transaction` | reports a transaction they didn't make | "maine ye payment kiya hi nahi" | escalate only (reason `fraud`) |
| `card_blocked` | card blocked, declined or needs unblocking | "mera debit card block ho gaya" | none |
| `kyc_issue` | KYC pending, rejected or stuck | "KYC 5 din se pending hai" | get_kyc_status |
| `emi_query` | asks about EMI amount, dates or conversion | "EMI kitni banegi 20000 pe?" | none |
| `cashback_missing` | promised cashback/reward not received | "cashback nahi mila offer ka" | get_transaction_status, none |
| `wallet_issue` | wallet balance, top-up or transfer problems | "wallet mein balance nahi dikh raha" | get_transaction_status, none |
| `network_issue` | no signal, slow data, call drops | "2 din se network nahi hai" | check_service_status |
| `recharge_not_credited` | recharge paid but plan/balance not applied | "recharge kiya par pack active nahi hua" | get_transaction_status |
| `bill_query` | questions a bill amount or charges | "is mahine ka bill zyada kyun aaya?" | get_bill_details |
| `plan_change` | wants to change or compare plans | "mujhe sasta plan chahiye" | none |
| `sim_issue` | SIM not working, replacement, activation | "nayi SIM activate nahi hui" | check_service_status, none |
| `data_balance` | asks remaining data/talktime | "kitna data bacha hai?" | get_bill_details |
| `login_issue` | can't log in, password, locked account | "app mein login nahi ho raha" | none |
| `otp_not_received` | OTP not arriving | "OTP nahi aa raha" | none |
| `update_account_details` | change email, phone, name, bank details | "email update karna hai" | none |
| `close_account` | wants to close or delete the account | "account band karna hai" | none |
| `policy_query` | general policy question, no specific order | "return policy kya hai?" | none |
| `complaint` | dissatisfied, no specific intent fits | "customer care wale baat hi nahi sunte" | none |
| `request_human` | asks for a human agent | "kisi insaan se baat karao" | escalate only (reason `customer_request`) |
| `feedback` | praise or suggestion | "delivery boy bahut acha tha" | none |
| `other` | off-topic or unintelligible | "hello" | none |

`get_bill_details` covers both billing and usage (data/talktime balance) for a mobile number.

## Escalation reasons (`escalate_to_human.args.reason`)
`fraud` (unauthorised transactions, account takeover), `legal` (legal threats, consumer court),
`abuse` (threats or harassment), `repeat_contact` (customer says it's the 3rd+ contact for the same
issue), `policy_exception` (asks for something only a human can approve), `customer_request`
(explicitly asks for a human).

## Urgency
| Level | When |
|---|---|
| `high` | money lost or stuck, fraud, service fully down, account locked, legal/abuse |
| `medium` | delayed or degraded, no money lost yet |
| `low` | information, plans, feedback |

## Language
`en`: English only. `hi`: Hindi in Devanagari script (English loanwords allowed).
`hinglish`: Hindi in Roman script, or any Hindi-English code-mix in Roman script.

## Entity keys (11)
| Key | Value convention |
|---|---|
| `order_id`, `transaction_id` | as written, without a leading `#` |
| `amount` | digits only, no currency symbol or commas: "₹1,299" -> `1299` |
| `payment_method` | one of `upi`, `card`, `netbanking`, `wallet`, `cod`, `emi` |
| `card_last4` | 4 digits; never record a full card number |
| `phone_number` | 10 digits, no `+91` |
| `pincode` | 6 digits |
| `date` | ISO `YYYY-MM-DD` when resolvable, else as written |
| `billing_month` | `YYYY-MM` |
| `product_name`, `plan_name` | as written, lower-cased |

These conventions guide labelling; normalisation for scoring is defined in the metrics task (T1.1).
