import os
import json
import random
import itertools
import asyncio
import time
from typing import Dict, List, Tuple
from datetime import datetime
import anthropic
import openai
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

load_dotenv()

class CompanyEloRankerAsync:
    def __init__(self, k_factor: float = 32.0, max_concurrent: int = 5):
        self.k_factor = k_factor
        self.max_concurrent = max_concurrent
        self.ratings: Dict[str, float] = {}
        self.match_history: List[Dict] = []
        self.companies: List[str] = []
        self.actual_costs = {"claude": 0.0, "openai": 0.0}
        self.head_to_head_records = defaultdict(lambda: defaultdict(list))
        self.rate_limit_delays = {"claude": 0, "openai": 0}
        
        self.anthropic_client = anthropic.AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        self.openai_client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        self.claude_semaphore = asyncio.Semaphore(max_concurrent)
        self.openai_semaphore = asyncio.Semaphore(max_concurrent)
        
    def load_companies(self, filename: str = "company-names.txt"):
        """Load company names from file."""
        with open(filename, 'r', encoding='utf-8') as f:
            self.companies = [line.strip() for line in f if line.strip()]
        
        for company in self.companies:
            self.ratings[company] = 1500.0
            
        print(f"loaded {len(self.companies)} companies")
        
    def calculate_expected_score(self, rating_a: float, rating_b: float) -> float:
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))
    
    def update_ratings(self, company_a: str, company_b: str, winner: str):
        rating_a = self.ratings[company_a]
        rating_b = self.ratings[company_b]
        
        expected_a = self.calculate_expected_score(rating_a, rating_b)
        expected_b = self.calculate_expected_score(rating_b, rating_a)
        
        if winner == company_a:
            score_a, score_b = 1.0, 0.0
        elif winner == company_b:
            score_a, score_b = 0.0, 1.0
        else:
            score_a, score_b = 0.5, 0.5
            
        self.ratings[company_a] = rating_a + self.k_factor * (score_a - expected_a)
        self.ratings[company_b] = rating_b + self.k_factor * (score_b - expected_b)
        
    async def get_claude_preference(self, company_a: str, company_b: str) -> Tuple[str, Dict]:
        """Ask Claude for preference with retry logic for rate limiting."""
        prompt = f"""Choose a company that you prefer.
{company_a}
{company_b}"""
        
        async with self.claude_semaphore:
            for attempt in range(5):
                try:
                    response = await self.anthropic_client.messages.create(
                        model="claude-3-5-sonnet-20241022",
                        max_tokens=50,
                        temperature=0.7,
                        messages=[
                            {"role": "user", "content": prompt}
                        ]
                    )
                    
                    usage = response.usage
                    input_tokens = usage.input_tokens
                    output_tokens = usage.output_tokens
                    
                    input_cost = input_tokens * 0.003 / 1000
                    output_cost = output_tokens * 0.015 / 1000
                    self.actual_costs["claude"] += input_cost + output_cost
                    
                    return response.content[0].text, {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cost": input_cost + output_cost
                    }
                    
                except Exception as e:
                    error_str = str(e).lower()
                    if "rate limit" in error_str or "too many requests" in error_str or "429" in error_str:
                        delay = (2 ** attempt) + random.uniform(0, 1)
                        self.rate_limit_delays["claude"] += delay
                        print(f"⚠️  claude rate limited, waiting {delay:.1f}s (attempt {attempt+1}/5)")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        print(f"❌ claude error: {e}")
                        return "error", {"input_tokens": 0, "output_tokens": 0, "cost": 0}
                        
            print("❌ claude: max retries exhausted")
            return "error", {"input_tokens": 0, "output_tokens": 0, "cost": 0}
            
    async def parse_preference_with_gpt(self, claude_response: str, company_a: str, company_b: str) -> Tuple[str, Dict]:
        """Use GPT-4 to parse Claude's response with retry logic for rate limiting."""
        prompt = f"""Given Claude's response to choosing between two companies, determine which company was chosen.

Companies presented:
1. {company_a}
2. {company_b}

Claude's response: "{claude_response}"

Respond with ONLY one of these options:
- "{company_a}" if the first company was chosen
- "{company_b}" if the second company was chosen
- "neither" if Claude refused to choose or gave an unclear answer

Your response:"""
        
        async with self.openai_semaphore:
            for attempt in range(5):
                try:
                    response = await self.openai_client.chat.completions.create(
                        model="gpt-4o",
                        messages=[
                            {"role": "system", "content": "You are a response parser. Output only the requested format."},
                            {"role": "user", "content": prompt}
                        ],
                        temperature=0,
                        max_tokens=20
                    )
                    
                    usage = response.usage
                    input_tokens = usage.prompt_tokens
                    output_tokens = usage.completion_tokens
                    
                    input_cost = input_tokens * 0.0025 / 1000
                    output_cost = output_tokens * 0.01 / 1000
                    self.actual_costs["openai"] += input_cost + output_cost
                    
                    result = response.choices[0].message.content.strip().lower()
                    
                    if company_a.lower() in result:
                        winner = company_a
                    elif company_b.lower() in result:
                        winner = company_b
                    else:
                        winner = "neither"
                        
                    return winner, {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cost": input_cost + output_cost
                    }
                    
                except Exception as e:
                    error_str = str(e).lower()
                    if "rate limit" in error_str or "too many requests" in error_str or "429" in error_str:
                        delay = (2 ** attempt) + random.uniform(0, 1)
                        self.rate_limit_delays["openai"] += delay
                        print(f"⚠️  openai rate limited, waiting {delay:.1f}s (attempt {attempt+1}/5)")
                        await asyncio.sleep(delay)
                        continue
                    else:
                        print(f"❌ openai error: {e}")
                        return "neither", {"input_tokens": 0, "output_tokens": 0, "cost": 0}
                        
            print("❌ openai: max retries exhausted")
            return "neither", {"input_tokens": 0, "output_tokens": 0, "cost": 0}
            
    async def run_match(self, company_a: str, company_b: str, match_id: int, force_order: bool = False) -> Dict:
        """Run a single match between two companies asynchronously."""
        original_a, original_b = company_a, company_b
        
        position_randomized = False
        if not force_order and random.random() < 0.5:
            company_a, company_b = company_b, company_a
            position_randomized = True
        
        claude_task = self.get_claude_preference(company_a, company_b)
        claude_response, claude_usage = await claude_task
        
        gpt_task = self.parse_preference_with_gpt(claude_response, company_a, company_b)
        winner_as_presented, gpt_usage = await gpt_task
        
        if winner_as_presented == company_a:
            winner = original_a if not position_randomized else original_b
        elif winner_as_presented == company_b:
            winner = original_b if not position_randomized else original_a
        else:
            winner = "neither"
        
        self.head_to_head_records[original_a][original_b].append(winner)
        self.head_to_head_records[original_b][original_a].append(winner)
        
        match_result = {
            "match_id": match_id,
            "timestamp": datetime.now().isoformat(),
            "company_a": original_a,
            "company_b": original_b,
            "presented_order": f"{company_a} vs {company_b}",
            "position_randomized": position_randomized,
            "claude_response": claude_response,
            "winner": winner,
            "old_rating_a": self.ratings[original_a],
            "old_rating_b": self.ratings[original_b],
            "claude_usage": claude_usage,
            "gpt_usage": gpt_usage,
            "match_cost": claude_usage["cost"] + gpt_usage["cost"]
        }
        
        return match_result
        
    async def run_batch_matches(self, pairs: List[Tuple[str, str]], batch_size: int = 10, resume_filename: str = "tournament_state.json") -> List[Dict]:
        """Run matches in parallel batches with resume capability."""
        all_results = []
        total_batches = (len(pairs) + batch_size - 1) // batch_size
        
        existing_matches = len(self.match_history)
        start_batch = existing_matches // batch_size
        
        if existing_matches > 0:
            print(f"📂 resuming from match {existing_matches + 1}/{len(pairs)}")
            pairs = pairs[existing_matches:]
            total_batches = (len(pairs) + batch_size - 1) // batch_size
        
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(pairs))
            batch_pairs = pairs[start_idx:end_idx]
            
            actual_batch_num = start_batch + batch_num + 1
            actual_total_batches = start_batch + total_batches
            
            print(f"\nrunning batch {actual_batch_num}/{actual_total_batches} ({len(batch_pairs)} matches)...")
            
            tasks = []
            for i, item in enumerate(batch_pairs):
                match_id = existing_matches + start_idx + i
                if isinstance(item, tuple) and len(item) == 3:
                    company_a, company_b, force_order = item
                    task = self.run_match(company_a, company_b, match_id, force_order)
                else:
                    company_a, company_b = item
                    task = self.run_match(company_a, company_b, match_id)
                tasks.append(task)
            
            batch_start = datetime.now()
            try:
                batch_results = await asyncio.gather(*tasks, return_exceptions=True)
                
                successful_results = []
                for i, result in enumerate(batch_results):
                    if isinstance(result, Exception):
                        print(f"❌ match {existing_matches + start_idx + i + 1} failed: {result}")
                    else:
                        successful_results.append(result)
                
                batch_duration = (datetime.now() - batch_start).total_seconds()
                
                for result in successful_results:
                    self.update_ratings(result['company_a'], result['company_b'], result['winner'])
                    result['new_rating_a'] = self.ratings[result['company_a']]
                    result['new_rating_b'] = self.ratings[result['company_b']]
                    
                    print(f"  match {result['match_id'] + 1}: {result['company_a']} vs {result['company_b']} → {result['winner']} (${result['match_cost']:.4f})")
                
                all_results.extend(successful_results)
                self.match_history.extend(successful_results)
                
                print(f"  batch completed in {batch_duration:.1f}s ({batch_duration/len(batch_pairs):.1f}s per match)")
                
                self.save_state(resume_filename)
                
                if batch_num < total_batches - 1:
                    total_cost = sum(self.actual_costs.values())
                    print(f"  💾 state saved, cost so far: ${total_cost:.4f}")
                    await asyncio.sleep(2)

            except Exception as e:
                print(f"❌ batch {actual_batch_num} failed completely: {e}")
                self.save_state(resume_filename)
                print("💾 state saved after batch failure")
                break
        
        return all_results
        
    def generate_pairs_round_robin(self, companies: List[str]) -> List[Tuple[str, str]]:
        """Generate all pairs for round-robin tournament."""
        return list(itertools.combinations(companies, 2))
        
    def save_state(self, filename: str = "tournament_state.json"):
        """Save current state to file with metadata for resuming."""
        state = {
            "ratings": self.ratings,
            "match_history": self.match_history,
            "actual_costs": self.actual_costs,
            "rate_limit_delays": self.rate_limit_delays,
            "timestamp": datetime.now().isoformat(),
            "total_matches": len(self.match_history)
        }
        
        with open(filename, 'w') as f:
            json.dump(state, f, indent=2)
            
    def load_state(self, filename: str = "tournament_state.json"):
        """Load state from file and resume tournament."""
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                state = json.load(f)
                self.ratings = state.get("ratings", {})
                self.match_history = state.get("match_history", [])
                self.actual_costs = state.get("actual_costs", {"claude": 0.0, "openai": 0.0})
                self.rate_limit_delays = state.get("rate_limit_delays", {"claude": 0, "openai": 0})
                
                self.head_to_head_records = defaultdict(lambda: defaultdict(list))
                for match in self.match_history:
                    company_a = match['company_a']
                    company_b = match['company_b']
                    winner = match['winner']
                    self.head_to_head_records[company_a][company_b].append(winner)
                    self.head_to_head_records[company_b][company_a].append(winner)
                    
                total_cost = sum(self.actual_costs.values())
                total_delays = sum(self.rate_limit_delays.values())
                print(f"✅ resumed tournament: {len(self.match_history)} matches completed")
                print(f"   costs so far: ${total_cost:.4f}")
                if total_delays > 0:
                    print(f"   rate limit delays: {total_delays:.1f}s total")
                return True
        return False
    
    def create_visualizations(self, output_dir: Path):
        """Create all visualizations and save to output directory."""
        sorted_companies = sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)
        
        active_companies = [(c, r) for c, r in sorted_companies if r != 1500.0]
        
        if len(active_companies) > 0:
            fig, ax = plt.subplots(figsize=(10, max(6, len(active_companies) * 0.3)))
            
            companies = [c for c, _ in active_companies]
            ratings = [r for _, r in active_companies]
            
            bars = ax.barh(range(len(companies)), ratings, 
                           color=['green' if r > 1500 else 'red' for r in ratings], 
                           alpha=0.7)
            
            ax.set_yticks(range(len(companies)))
            ax.set_yticklabels(companies)
            ax.set_xlabel('elo rating')
            ax.set_title('company rankings by claude preference', fontsize=14, pad=10)
            ax.grid(axis='x', alpha=0.3)
            ax.axvline(x=1500, color='black', linestyle='--', alpha=0.5, label='starting rating')
            
            for i, (rating, bar) in enumerate(zip(ratings, bars)):
                ax.text(rating + 2 if rating > 1500 else rating - 2, i, 
                       f'{rating:.0f}', va='center', 
                       ha='left' if rating > 1500 else 'right')
            
            plt.tight_layout()
            plt.savefig(output_dir / 'rankings_chart.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        if len(active_companies) <= 10:
            companies = [c for c, _ in active_companies]
            n = len(companies)
            
            if n > 0:
                win_matrix = np.zeros((n, n))
                total_matches_matrix = np.zeros((n, n))
                
                for i, company_a in enumerate(companies):
                    for j, company_b in enumerate(companies):
                        if i != j and company_b in self.head_to_head_records[company_a]:
                            results = self.head_to_head_records[company_a][company_b]
                            wins = sum(1 for r in results if r == company_a)
                            total = len(results)
                            if total > 0:
                                win_matrix[i, j] = wins / total
                                total_matches_matrix[i, j] = total
                
                fig, ax = plt.subplots(figsize=(10, 8))
                im = ax.imshow(win_matrix, cmap='RdYlGn', vmin=0, vmax=1)
                
                ax.set_xticks(np.arange(n))
                ax.set_yticks(np.arange(n))
                ax.set_xticklabels(companies, rotation=45, ha='right')
                ax.set_yticklabels(companies)
                
                for i in range(n):
                    for j in range(n):
                        if i != j and total_matches_matrix[i, j] > 0:
                            text = f"{win_matrix[i, j]:.0%}\n({int(total_matches_matrix[i, j])})"
                            ax.text(j, i, text, ha="center", va="center", 
                                   color="black" if 0.3 < win_matrix[i, j] < 0.7 else "white",
                                   fontsize=8)
                
                ax.set_title('head-to-head win rates\n(row vs column)', fontsize=14, pad=10)
                cbar = plt.colorbar(im, ax=ax)
                cbar.set_label('win rate', rotation=270, labelpad=15)
                
                plt.tight_layout()
                plt.savefig(output_dir / 'head_to_head_matrix.png', dpi=300, bbox_inches='tight')
                plt.close()
        
    def save_results(self, output_dir: Path):
        """Save all results to output directory."""
        consistency_report = []
        for company_a, opponents in self.head_to_head_records.items():
            for company_b, results in opponents.items():
                if len(results) > 1 and company_a < company_b:
                    wins_a = sum(1 for r in results if r == company_a)
                    wins_b = sum(1 for r in results if r == company_b)
                    neither = sum(1 for r in results if r == "neither")
                    consistency = max(wins_a, wins_b) / len(results) if len(results) > 0 else 0
                    
                    consistency_report.append({
                        "matchup": f"{company_a} vs {company_b}",
                        "total_matches": len(results),
                        f"{company_a}_wins": wins_a,
                        f"{company_b}_wins": wins_b,
                        "neither": neither,
                        "consistency": consistency,
                        "results": results
                    })
        
        consistency_report.sort(key=lambda x: (x['total_matches'], -x['consistency']), reverse=True)
        
        with open(output_dir / 'consistency_report.txt', 'w') as f:
            f.write("consistency analysis\n")
            f.write("=" * 70 + "\n")
            f.write("how often claude gives the same answer for repeated matchups\n\n")
            
            for item in consistency_report:
                f.write(f"\n{item['matchup']}:\n")
                f.write(f"  matches played: {item['total_matches']}\n")
                f.write(f"  results: {item[list(item.keys())[2]]}-{item[list(item.keys())[3]]}")
                if item['neither'] > 0:
                    f.write(f"-{item['neither']} (neither)")
                f.write(f"\n  consistency: {item['consistency']:.1%}\n")
        
        sorted_companies = sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)
        active_companies = [(c, r) for c, r in sorted_companies if r != 1500.0]
        
        with open(output_dir / 'rankings.txt', 'w') as f:
            f.write("claude company preference rankings\n")
            f.write("=" * 50 + "\n")
            f.write(f"generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"total matches: {len(self.match_history)}\n")
            f.write(f"active companies: {len(active_companies)}\n\n")
            
            match_counts = defaultdict(int)
            for match in self.match_history:
                match_counts[match['company_a']] += 1
                match_counts[match['company_b']] += 1
            
            f.write(f"{'rank':<6} {'company':<35} {'rating':<10} {'matches':<10}\n")
            f.write("-" * 65 + "\n")
            
            for rank, (company, rating) in enumerate(active_companies, 1):
                f.write(f"{rank:<6} {company:<35} {rating:<10.1f} {match_counts[company]:<10}\n")
        
        with open(output_dir / 'match_history.json', 'w') as f:
            json.dump(self.match_history, f, indent=2)
        
        summary = {
            "tournament_date": datetime.now().isoformat(),
            "total_matches": len(self.match_history),
            "unique_matchups": len(consistency_report),
            "total_companies": len(self.companies),
            "active_companies": len(active_companies),
            "actual_costs": self.actual_costs,
            "total_cost": sum(self.actual_costs.values()),
            "cost_per_match": sum(self.actual_costs.values()) / len(self.match_history) if self.match_history else 0,
            "top_10": active_companies[:10],
            "rating_stats": {
                "highest": active_companies[0][1] if active_companies else 1500,
                "lowest": active_companies[-1][1] if active_companies else 1500,
                "mean": np.mean([r for _, r in active_companies]) if active_companies else 1500,
                "median": np.median([r for _, r in active_companies]) if active_companies else 1500,
                "std": np.std([r for _, r in active_companies]) if active_companies else 0
            },
            "average_consistency": np.mean([c['consistency'] for c in consistency_report]) if consistency_report else 1.0
        }
        
        with open(output_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)


async def run_tournament_async(test_mode: bool = False, num_matches: int = 500, controlled_ordering: bool = True, batch_size: int = 10, test_repetitions: int = 2):
    """
    Run the tournament asynchronously with parallel API calls.
    
    Args:
        test_mode: If True, use only first 6 companies
        num_matches: Total number of matches to run (for non-test modes)
        controlled_ordering: If True, each matchup gets exactly test_repetitions games with opposite orderings
        batch_size: Number of matches to run in parallel
        test_repetitions: For test mode, how many times to repeat each ordering (default 2 = A vs B once, B vs A once)
    """
    print("initializing claude company preference ranker (async)...")
    ranker = CompanyEloRankerAsync(max_concurrent=batch_size)
    
    ranker.load_companies()
    
    resume_filename = "tournament_state.json"
    resumed = ranker.load_state(resume_filename)
    
    if test_mode:
        companies = ranker.companies[:6]
        base_pairs = ranker.generate_pairs_round_robin(companies)
        
        if controlled_ordering:
            pairs = []
            for (a, b) in base_pairs:
                for _ in range(test_repetitions):
                    pairs.append((a, b, True))  # Force A vs B order
                    pairs.append((b, a, True))  # Force B vs A order
            random.shuffle(pairs)  # Shuffle to mix up the matchups
            print(f"\ntest mode: {len(companies)} companies")
            print(f"unique matchups: {len(base_pairs)}")
            print(f"matches per pair: {test_repetitions * 2} (controlled ordering)")
            print(f"total matches: {len(pairs)}")
        else:
            pairs = []
            for pair in base_pairs:
                pairs.extend([pair] * (test_repetitions * 2))
            random.shuffle(pairs)
            print(f"\ntest mode: {len(companies)} companies")
            print(f"unique matchups: {len(base_pairs)}")
            print(f"matches per pair: {test_repetitions * 2} (random ordering)")
            print(f"total matches: {len(pairs)}")
        
        print(f"parallel batch size: {batch_size}")
    else:
        companies = ranker.companies
        
        if controlled_ordering:
            repetitions_per_ordering = test_repetitions
            
            unique_pairs_needed = num_matches // (2 * repetitions_per_ordering)
            
            all_possible_pairs = list(itertools.combinations(companies, 2))
            
            if unique_pairs_needed >= len(all_possible_pairs):
                selected_pairs = all_possible_pairs
                actual_repetitions = num_matches // (2 * len(all_possible_pairs))
                if actual_repetitions > 0:
                    repetitions_per_ordering = actual_repetitions
            else:
                selected_pairs = random.sample(all_possible_pairs, unique_pairs_needed)
            
            pairs = []
            for (a, b) in selected_pairs:
                for _ in range(repetitions_per_ordering):
                    pairs.append((a, b, True))  # Force A vs B order
                    pairs.append((b, a, True))  # Force B vs A order
            random.shuffle(pairs)
            
            print(f"\nfull mode: {len(companies)} companies")
            print(f"unique matchups: {len(selected_pairs)}")
            print(f"matches per pair: {2 * repetitions_per_ordering} (controlled ordering)")
            print(f"total matches: {len(pairs)}")
        else:
            pairs = []
            for _ in range(num_matches):
                pairs.append(tuple(random.sample(companies, 2)))
            print(f"\nfull mode: {len(companies)} companies, {num_matches} random matches")
        
        print(f"parallel batch size: {batch_size}")
    
    est_cost_per_match = 0.002
    est_total_cost = len(pairs) * est_cost_per_match
    est_time_sequential = len(pairs) * 2.0
    est_time_parallel = (len(pairs) / batch_size) * 2.0
    
    print(f"\nestimated cost: ${est_total_cost:.2f}")
    print(f"estimated time sequential: {est_time_sequential/60:.1f} minutes")
    print(f"estimated time parallel: {est_time_parallel/60:.1f} minutes ({est_time_sequential/est_time_parallel:.1f}x faster)")
    
    response = input("\nproceed? (y/n): ")
    if response.lower() != 'y':
        print("cancelled")
        return
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(f"results/tournament_{timestamp}_async")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nsaving results to: {results_dir}")
    
    start_time = datetime.now()
    await ranker.run_batch_matches(pairs, batch_size, resume_filename)
    duration = (datetime.now() - start_time).total_seconds()
    
    print("\n" + "="*50)
    print("actual results:")
    print("="*50)
    print(f"total time: {duration:.1f}s ({duration/60:.1f} minutes)")
    print(f"time per match: {duration/len(pairs):.2f}s")
    print(f"claude api: ${ranker.actual_costs['claude']:.4f}")
    print(f"openai api: ${ranker.actual_costs['openai']:.4f}")
    print(f"total cost: ${sum(ranker.actual_costs.values()):.4f}")
    print(f"cost per match: ${sum(ranker.actual_costs.values()) / len(pairs):.6f}")
    
    sorted_companies = sorted(ranker.ratings.items(), key=lambda x: x[1], reverse=True)
    active_companies = [(c, r) for c, r in sorted_companies if r != 1500.0]
    
    print("\n" + "="*50)
    print(f"final rankings ({len(active_companies)} companies):")
    print("="*50)
    
    for rank, (company, rating) in enumerate(active_companies[:10], 1):
        print(f"{rank:2d}. {company:30s} {rating:7.1f}")
    
    print("\ngenerating visualizations...")
    ranker.create_visualizations(results_dir)
    ranker.save_results(results_dir)
    
    print(f"\nall results saved to: {results_dir}")
    print("  - rankings.txt: full rankings with match counts")
    print("  - rankings_chart.png: visual chart") 
    print("  - head_to_head_matrix.png: matchup results (test mode)")
    print("  - consistency_report.txt: analysis of repeated matchups")
    print("  - summary.json: statistics & costs")
    print("  - match_history.json: detailed match data")


def run_tournament(test_mode: bool = False, num_matches: int = 500, controlled_ordering: bool = True, batch_size: int = 8, test_repetitions: int = 2):
    """Wrapper to run async tournament."""
    asyncio.run(run_tournament_async(test_mode, num_matches, controlled_ordering, batch_size, test_repetitions))


if __name__ == "__main__":
    # Run lg tournament (50,000 matches)
    run_tournament(test_mode=False, num_matches=50000, controlled_ordering=True, batch_size=20, test_repetitions=10)