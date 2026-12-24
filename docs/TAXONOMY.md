# Taxonomy and labelling guide (v1)

Source of truth for values: `src/triagelm/schemas/` (`taxonomy.py`, `tools.py`). Decision record: ADR-0004.
The definition tables below (intents, escalation reasons, urgency, language, entity conventions) are
mirrored in `schemas/taxonomy.py`, which prompts and generation read; a test keeps the two equal.
Use this guide when labelling test sets (T0.4: `test_v0` is Claude-drafted, ADR-0006) and when
checking generated data. Examples here must never appear in any test set (a test enforces this).
Examples below are illustrations only; never copy them into `data/eval/frozen/`.

## Labelling rules
1. **One intent per message**: pick the customer's main ask. If two asks carry equal weight, pick
   the one that needs action (money, account access) over the one that needs information.
2. **Specific beats general**: `complaint` only when no specific intent fits (e.g. rude agent,
   slow support). "paisa wapas nahi mila, service bekaar hai" is `refund_status`, not `complaint`.
3. **Tool must be allowed for the intent** (`ALLOWED_TOOLS`); `escalate_to_human` is always allowed
   but use it only for one of the escalation reasons below.
4. **Extract every identifier present** into `entities`, and copy it into the tool's args when the
   tool takes that arg. When the message has no identifier, omit the key; never write an empty
   value (`""` fails validation).
5. **Reply**: short, policy-correct, same language as the message, no promises the policy KB doesn't
   support.
6. **Question vs problem** (added after the test_v0 adjudication, ADR-0006): a general question about
   how something works, with no problem or request of the customer's own ("what's the warranty period on
   headphones?", "how long are vouchers valid?"), is `policy_query`. Exceptions: intents whose definition itself
   covers questions (`emi_query`, `plan_change`, `bill_query`, `data_balance`).
7. **Lookup tool or `none`**: when both are allowed, use the lookup tool if the answer depends on the
   customer's own record (an order, payment or number), and `none` if the policy alone answers it.

## Intents (33)

| Intent | Use when the customer... | Example | Tools |
|---|---|---|---|
| `order_status` | asks where an order is | "parcel ab kis city mein hai?" | get_order_status |
| `delivery_delayed` | says delivery is late vs the promised date | "expected date kal thi, parcel abhi bhi raste mein hai" | get_order_status |
| `cancel_order` | wants to cancel an order | "galat colour select ho gaya, order rok do" | cancel_order |
| `return_request` | wants to return an item | "jacket fit nahi hui, wapas bhejni hai" | get_order_status, none |
| `exchange_request` | wants a different size/colour/item instead | "isko bade size se badal sakte ho?" | get_order_status, none |
| `refund_status` | asks about a refund for an order | "return ka paisa account mein kab aayega?" | get_refund_status |
| `wrong_item` | received a different item | "dabbe mein kisi aur brand ka shampoo nikla" | get_order_status, none |
| `damaged_item` | received a broken or defective item | "glass ka jar toota hua pahuncha" | get_order_status, none |
| `missing_item` | package arrived without an item | "parcel mein sirf ek joota tha, doosra gayab" | get_order_status, none |
| `change_delivery_address` | wants to change the delivery address | "ghar shift kiya hai, naya pata daalna hai" | get_order_status, none |
| `payment_failed` | payment failed, incl. money deducted but not received | "checkout pe payment atak gaya aur account se debit ho gaya" | get_transaction_status |
| `double_charged` | was charged twice for one purchase | "ek hi bill ka debit statement mein do jagah dikh raha" | get_transaction_status |
| `unauthorized_transaction` | reports a transaction they didn't make | "ye debit meri taraf se nahi hua, kisi ne account use kiya" | escalate only (reason `fraud`) |
| `card_blocked` | card blocked, declined or needs unblocking | "credit card achanak se band ho gaya" | none |
| `kyc_issue` | KYC pending, rejected or stuck | "documents upload kiye the, verification ab tak adhoora hai" | get_kyc_status |
| `emi_query` | asks about EMI amount, dates or conversion | "teen mahine ki kisht kitni padegi?" | none |
| `cashback_missing` | promised cashback/reward not received | "offer ka reward abhi tak credit nahi hua" | get_transaction_status, none |
| `wallet_issue` | wallet balance, top-up or transfer problems | "top-up ke baad bhi purana balance dikha raha hai" | get_transaction_status, none |
| `network_issue` | no signal, slow data, call drops | "ghar ke andar signal bilkul gayab hai" | check_service_status |
| `recharge_not_credited` | recharge paid but plan/balance not applied | "payment ho gayi lekin plan chalu nahi hua" | get_transaction_status |
| `bill_query` | questions a bill amount or charges | "postpaid bill mein extra charge kahan se aaya?" | get_bill_details |
| `plan_change` | wants to change or compare plans | "unlimited calling wala pack lena hai" | none |
| `sim_issue` | SIM not working, replacement, activation | "phone sim card detect nahi kar raha" | check_service_status, none |
| `data_balance` | asks remaining data/talktime | "is hafte ka quota kitna use hua?" | get_bill_details |
| `login_issue` | can't log in, password, locked account | "password daalne ke baad bhi app andar nahi jaane deta" | none |
| `otp_not_received` | OTP not arriving | "verification code SMS pe nahi pahuncha" | none |
| `update_account_details` | change email, phone, name, bank details | "profile mein naam ki spelling theek karni hai" | none |
| `close_account` | wants to close or delete the account | "meri profile hamesha ke liye hata do" | none |
| `policy_query` | general policy question, no specific order | "warranty claim ke rules kya hain?" | none |
| `complaint` | dissatisfied, no specific intent fits | "chat support ne teen baar baat beech mein kaat di" | none |
| `request_human` | asks for a human agent | "mera case kisi senior ko forward karo" | escalate only (reason `customer_request`) |
| `feedback` | praise or suggestion | "packing bahut badhiya thi, shukriya" | none |
| `other` | off-topic or unintelligible | "aaj cricket match kaun jeeta?" | none |

`get_bill_details` covers both billing and usage (data/talktime balance) for a mobile number.

## Escalation reasons (`escalate_to_human.args.reason`)
| Reason | When |
|---|---|
| `fraud` | unauthorised transactions, account takeover |
| `legal` | legal threats, consumer court |
| `abuse` | threats or harassment |
| `repeat_contact` | customer says it's the 3rd+ contact for the same issue |
| `policy_exception` | asks for something only a human can approve |
| `customer_request` | explicitly asks for a human |

## Urgency
| Level | When |
|---|---|
| `high` | money lost or stuck, fraud, service fully down, account locked, legal/abuse |
| `medium` | delayed or degraded, no money lost yet |
| `low` | information, plans, feedback |

Urgency rules (from the test_v0 adjudication; product rules since ADR-0013):
- A refund is `high` only when the customer says it is late or overdue, or that this is a repeat
  contact. A plain status ask is `medium`.
- A blocked or declined card is `medium` unless there's fraud or lost money.
- A failed transfer with no debit mentioned is `medium`.
- A routine request (return, exchange, profile or bank-detail change) with no delay, deadline or
  money at risk is `low`. A lost registered number is `medium`, because account access is at risk.
- "Not shipped yet" with an empty tracking page counts as degraded, so `medium`.
- A SIM that doesn't work at all (new or damaged) counts as service fully down, so `high`.
- A policy question stays `low` even when a suspicious event prompted it, unless the customer
  reports a loss or shared credentials.

## Language
| Value | When |
|---|---|
| `en` | English only, including a message with no Hindi words |
| `hi` | Hindi in Devanagari script (English loanwords allowed) |
| `hinglish` | Hindi in Roman script, or any Hindi-English code-mix in Roman script, including Roman text with a few Devanagari words |

## Entity keys (11)
| Key | Value convention |
|---|---|
| `order_id`, `transaction_id` | as written, without a leading `#` |
| `amount` | digits only, no currency symbol or commas: "₹1,299" -> `1299` |
| `payment_method` | one of `upi`, `card`, `netbanking`, `wallet`, `cod`, `emi`; record it whenever the message names the instrument used or affected (e.g. "UPI se bheja tha" -> `upi`; an EMI question -> `emi`) |
| `card_last4` | 4 digits; never record a full card number |
| `phone_number` | 10 digits, no `+91` |
| `pincode` | 6 digits |
| `date` | an explicit calendar date only: ISO `YYYY-MM-DD`, or as written if the year is missing. Relative times ("kal", "3 days ago", "last week") are not recorded |
| `billing_month` | `YYYY-MM` |
| `product_name`, `plan_name` | a specific product or plan as written, lower-cased, never a category ("electronics", "fashion"); for a missing part, the product that was ordered ("charger missing from the phone box" -> `phone`) |

These conventions guide labelling; normalisation for scoring is defined in the metrics task (T1.1).
