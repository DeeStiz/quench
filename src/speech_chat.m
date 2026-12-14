#import "speech_chat.h"
#include <curl/curl.h>
static size_t receive(char *ptr, size_t size, size_t n, void *ctx) {
  NSMutableData *d = (__bridge NSMutableData *)ctx;
  if (size * n > 1024 * 1024 - d.length)
    return 0;
  [d appendBytes:ptr length:size * n];
  return size * n;
}

static int cancelled(void *ctx) { return ctx && *(_Atomic bool *)ctx; }
static int progress(void *ctx, curl_off_t a, curl_off_t b, curl_off_t c,
                    curl_off_t d) {
  (void)a;
  (void)b;
  (void)c;
  (void)d;
  return cancelled(ctx);
}
static NSDictionary *request_json(NSDictionary *body, _Atomic bool *cancel) {
  NSData *request = nil;
  if (body) {
    request = [NSJSONSerialization dataWithJSONObject:body options:0 error:nil];
    if (!request)
      return nil;
  }
  NSMutableData *data = [NSMutableData data];
  CURL *c = curl_easy_init();
  if (!c)
    return nil;
  struct curl_slist *headers =
      curl_slist_append(NULL, "Content-Type: application/json");
  curl_easy_setopt(c, CURLOPT_URL,
                   body ? "http://127.0.0.1:8090/v1/chat/completions"
                        : "http://127.0.0.1:8090/v1/models");
  curl_easy_setopt(c, CURLOPT_PROXY, "");
  curl_easy_setopt(c, CURLOPT_TIMEOUT, body ? 180L : 10L);
  curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers);
  if (body) {
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, request.bytes);
    curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE, (long)request.length);
  }
  curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, receive);
  curl_easy_setopt(c, CURLOPT_WRITEDATA, (__bridge void *)data);
  curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
  curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, progress);
  curl_easy_setopt(c, CURLOPT_XFERINFODATA, cancel);
  CURLcode status = curl_easy_perform(c);
  long code = 0;
  curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
  curl_easy_cleanup(c);
  curl_slist_free_all(headers);
  if (cancelled(cancel))
    return nil;
  if (status != CURLE_OK || code != 200) {
    fprintf(stderr, "local Quench request failed (HTTP %ld, %s)\n", code,
            curl_easy_strerror(status));
    return nil;
  }
  id result = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  return [result isKindOfClass:NSDictionary.class] ? result : nil;
}

BOOL speech_registered(NSString *model) {
  NSDictionary *catalog = request_json(nil, NULL);
  if (![catalog[@"data"] isKindOfClass:NSArray.class])
    return NO;
  for (id item in catalog[@"data"])
    if ([item isKindOfClass:NSDictionary.class] && [item[@"id"] isEqual:model])
      return YES;
  return NO;
}

static NSString *complete_content(NSDictionary *result, BOOL *limited) {
  if (![result[@"choices"] isKindOfClass:NSArray.class])
    return nil;
  id first = [result[@"choices"] firstObject];
  if (![first isKindOfClass:NSDictionary.class])
    return nil;
  *limited = [first[@"finish_reason"] isEqual:@"length"];
  if (![first[@"finish_reason"] isEqual:@"stop"] ||
      ![first[@"message"] isKindOfClass:NSDictionary.class])
    return nil;
  id content = first[@"message"][@"content"];
  return [content isKindOfClass:NSString.class] ? content : nil;
}

NSString *speech_chat(NSString *model, NSArray *messages, BOOL thinking,
                      _Atomic bool *cancel) {
  for (;;) {
    if (cancelled(cancel))
      return nil;
    NSDictionary *body = @{
      @"model" : model,
      @"messages" : messages,
      @"temperature" : @0,
      @"enable_thinking" : @(thinking),
      @"max_tokens" : thinking ? @1024 : @256
    };
    BOOL limited = NO;
    NSString *answer = complete_content(request_json(body, cancel), &limited);
    if (!limited || !thinking || cancelled(cancel))
      return answer;
    // Never speak truncated text or the model's internal reasoning.
    fprintf(stderr, "Reasoning limit reached. Retrying without thinking.\n");
    thinking = NO;
  }
}

@implementation SpeechConversation {
  NSMutableArray *_history;
  NSString *_instruction;
  NSUInteger _bytes;
}

- (instancetype)initWithInstruction:(NSString *)instruction {
  if ((self = [super init])) {
    _history = [NSMutableArray array];
    _instruction = instruction;
  }
  return self;
}
- (NSArray *)messagesFor:(NSString *)heard {
  NSString *system =
      @"You are talking with the user by voice. Treat the latest message as a "
      @"speech transcript. Answer the actual question first. Use relevant "
      @"context and the user's latest corrections. If a key word is unclear or "
      @"missing, ask a focused question instead of guessing. Don't claim to "
      @"see, look up or do things you cannot. Use natural spoken English, "
      @"spell out numbers, skip formatting, and usually keep it to one to "
      @"three sentences. Explain more when asked.";
  if (_instruction.length)
    system = [system stringByAppendingFormat:@"\n%@", _instruction];
  NSMutableArray *messages = [NSMutableArray
      arrayWithObject:@{@"role" : @"system", @"content" : system}];
  [messages addObjectsFromArray:_history];
  [messages addObject:@{@"role" : @"user", @"content" : heard}];
  return messages;
}

- (void)remember:(NSString *)heard answer:(NSString *)answer {
  if (!heard.length || !answer.length)
    return;
  [_history addObject:@{@"role" : @"user", @"content" : heard}];
  [_history addObject:@{@"role" : @"assistant", @"content" : answer}];
  _bytes += [heard lengthOfBytesUsingEncoding:NSUTF8StringEncoding] +
            [answer lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
  // Drop whole exchanges. Bound unusually verbose sessions by bytes as well.
  while (_history.count > 24 || _bytes > 16384) {
    for (int i = 0; i < 2; i++)
      _bytes -= [_history[i][@"content"]
          lengthOfBytesUsingEncoding:NSUTF8StringEncoding];
    [_history removeObjectsInRange:NSMakeRange(0, 2)];
  }
}
@end
